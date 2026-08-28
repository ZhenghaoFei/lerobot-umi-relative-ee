# From UMI Data to a Robot Policy with the LeRobot Framework

LeRobot is an excellent framework for training and deploying robot policies. Its [action-representation guide](https://huggingface.co/docs/lerobot/main/en/action_representations) covers joint space, end-effector (EE) space, and absolute, relative, and delta actions. However, most end-to-end examples for popular policies such as [ACT](https://huggingface.co/docs/lerobot/main/en/act), [π0.5](https://huggingface.co/docs/lerobot/main/en/pi05), and [SmolVLA](https://huggingface.co/docs/lerobot/main/en/smolvla) still begin with data collected by teleoperating a robot, usually in joint space.

UMI-style collection starts from a different place. A person demonstrates the task with a handheld device, without a robot in the loop. The resulting data is less tied to one robot's joint layout and can be collected much faster than conventional teleoperation data. It can also be reused across different robots, provided that they share a compatible end-effector setup, observation viewpoint, workspace, and control interface.

The original [UMI work](https://arxiv.org/html/2402.10329) explains the representation clearly, and LeRobot now provides many of the required building blocks. What is harder to find is a complete account of how they fit together: what UMI data should look like as a LeRobot dataset, how relative EE actions and their normalization statistics should be constructed, and how the resulting policy should be connected to a real robot.

LeRobot is steadily adding support for EE-space and relative-action workflows, but using detached UMI data is not yet as straightforward as training on a standard joint-space teleoperation dataset. We wrote this post to explain the remaining conceptual gap through one working example.

## Robot Arm Hardware

Before discussing the dataset, it is worth saying something about the robot arm. Detached UMI data assumes that the deployment robot can accurately follow the demonstrated EE trajectory. This assumption is easy to overlook because trajectory tracking is not part of the handheld dataset.

Low-cost SO-101-style arms are excellent platforms for accessible robot learning, but their servo backlash, compliance, position error, and limited control bandwidth make smooth Cartesian trajectory tracking difficult. These limitations are less exposed in a conventional joint-space teleoperation dataset: the demonstrations are collected through the same kind of mechanism, so the recorded data already contains some of the robot's tracking behavior. A detached UMI demonstration instead records the person's motion, leaving the deployment arm responsible for reproducing it.

This tracking requirement helps explain why entry-level LeRobot examples tend to favor joint-space control. For our UMI-style experiments, we use a Piper arm. Its more capable actuation and more repeatable trajectory tracking reduce the gap between the EE path predicted by the policy and the path executed in the world. Piper does not eliminate the need for good inverse kinematics, interpolation, safety limits, or latency handling, but it gives the policy a much better physical interface.

<table>
  <tr>
    <td width="50%"><img src="assets/sroi-device.jpg" alt="Handheld SROI data-collection device"></td>
    <td width="50%"><img src="assets/piper-arm-with-sroi-same-gripper.jpg" alt="Piper arm fitted with the SROI camera and gripper"></td>
  </tr>
  <tr>
    <td align="center"><em>(a) Handheld SROI device</em></td>
    <td align="center"><em>(b) Piper deployment setup</em></td>
  </tr>
</table>

*Figure 1. The handheld device and robot use the same camera and gripper geometry. This reduces both visual and tool-frame mismatch between data collection and deployment.*

## UMI Data Collection Device

Our main task is strawberry picking, for which we built a custom UMI-style collection device called SROI. Strawberry harvesting shaped the gripper design, but the device and the ideas in this post are not limited to that task. At the policy level, SROI is a general handheld UMI device that records egocentric visual observations, six-degree-of-freedom motion, and gripper state.

<div align="center">
  <video controls playsinline preload="metadata" width="420">
    <source src="assets/sroi-datacollection-demo-web.mp4" type="video/mp4">
    <a href="assets/sroi-datacollection-demo-web.mp4">Download the SROI data-collection video.</a>
  </video>
</div>

*Video 1. Collecting a strawberry-picking demonstration with SROI. The operator directly performs the task with the handheld device; no robot is involved during recording.*

This post focuses on preparing and using the data, so we will not go deeply into the mechanical design. The [SROI hardware](https://github.com/AgRoboticsResearch/sroi_v2) uses a RealSense D405 stereo camera and a gripper instrumented with AprilTags. It records synchronized stereo observations; the processing pipeline estimates the metric 6D trajectory and gripper openness for each demonstration. The complete [data-processing and LeRobot conversion pipeline](https://github.com/AgRoboticsResearch/sroi_dataprocess) is also open source.

## UMI-Style LeRobot Dataset

We do not introduce a new storage format. The converted data remains a standard LeRobot v3 dataset: low-dimensional values are stored in Parquet, camera observations are stored as video, and LeRobot metadata describes the episodes, tasks, frame rate, feature schema, and statistics. It can still be loaded with the standard `LeRobotDataset` API.

What changes is the meaning and source of the features. A typical official teleoperation dataset records the follower robot's measured state together with the action produced by the leader arm or another teleoperator. The official [SO-100 EE-space example](https://github.com/huggingface/lerobot/tree/main/examples/so100_to_so100_EE) converts the follower joints into an EE observation through forward kinematics and converts the leader joints into an EE action. It uses EE space, but the data is still collected with a robot in the loop.

Detached UMI data has no follower robot and therefore no measured robot state. SROI provides a synchronized camera stream and a reconstructed handheld EE trajectory instead. The following is an abridged excerpt from the actual validation dataset's `meta/info.json` (file-path and indexing features are omitted here for readability):

```json
{
  "codebase_version": "v3.0",
  "total_episodes": 100,
  "total_frames": 9274,
  "total_tasks": 1,
  "fps": 30,
  "features": {
    "observation.images.camera": {
      "dtype": "video",
      "shape": [480, 640, 3],
      "names": ["height", "width", "channels"]
    },
    "action": {
      "dtype": "float32",
      "shape": [7],
      "names": [
        "ee.x", "ee.y", "ee.z",
        "ee.wx", "ee.wy", "ee.wz",
        "ee.gripper_pos"
      ]
    }
  }
}
```

LeRobot v3 stores the task text separately from `info.json`. In this dataset, `meta/tasks.parquet` contains:

```text
task_index: 0
task: "pick the strawberry"
```

Each frame carries `task_index = 0`, which links it to this language instruction.

The most visible difference from a robot-collected LeRobot dataset is what is absent: there is no `observation.state` feature. The images come from the handheld UMI camera rather than a follower robot, and the action comes from the reconstructed demonstration trajectory rather than a live teleoperator command. Robot dynamics are therefore absent from the recording.

The SROI dataset therefore stores only three policy-relevant fields: `observation.images.camera`, the language task, and a seven-dimensional `action`. Position is metric XYZ, orientation is an axis-angle rotation vector in radians, and the last value is normalized gripper openness. For each image at time `t`, the action is the target pose at the next timestep. The final frame repeats the final pose.

![Example RGB observation from the SROI LeRobot dataset](assets/sroi-dataset-observation.png)

*Figure 2. One RGB observation from the LeRobot dataset. Each frame is paired with the task description and the next absolute 7D EE target; there is no measured robot state in the detached demonstration.*

It may seem natural to store the final 10D relative action directly, but we deliberately keep the on-disk action absolute. The same-base relative trajectory depends on the current reference pose and the requested action horizon, so it is better constructed by the training processor. This keeps the dataset inspectable and independent of a particular policy configuration.

The missing `observation.state` is handled differently during training and deployment. During training, we derive motion state from adjacent absolute actions in the recorded trajectory. During deployment, we do not derive the robot state from old predictions; we read the real robot joints and compute its current EE pose through forward kinematics. The processor then places the training and deployment states into the same model-facing relative representation.

We also preserve two pieces of provenance that are especially important for detached data: the camera calibration and the gripper-normalization manifest. They are stored with the dataset metadata rather than used as ordinary policy inputs. This makes the physical meaning of the reconstructed trajectory and normalized gripper value recoverable when datasets are inspected or merged later.

For a complete reference, we have open-sourced the [SROI V2 strawberry-picking dataset](https://huggingface.co/datasets/zfff/sroiv2_strawberry_picking_lab_1459_occlusion) on Hugging Face. It contains 1,459 demonstrations in the same LeRobot v3 format and can be used to inspect the full metadata, video observations, and action data described here.





## The key idea of UMI relative action representation
None of the action mathematics below is a new representation proposed by SROI. Same-base relative trajectories are a central idea in UMI and are now described directly in LeRobot's action-representation documentation. Our aim is simply to explain how those ideas fit together in one real project.

A handheld device and a robot arm do not share a reliable global coordinate frame. The demonstrator may start in a different place for every episode, and the tracker or camera frame is not the robot's base frame anyway. If we train on absolute robot coordinates, the policy has to learn an arbitrary coordinate system before it can learn the task.

UMI-style actions avoid that problem by expressing a whole future trajectory relative to the current end-effector pose. If \(\mathbf{T}_t\) is the robot's current pose and \(\mathbf{T}_{t+k}\) is the demonstrated pose at future step \(k\), the relative target is:

$$
\mathbf{T}^{\mathrm{rel}}_{t,k}
=
\mathbf{T}_{t}^{-1}\mathbf{T}_{t+k}.
$$

The important word is *current*. Every action in the chunk uses the same reference pose. This is different from chaining small deltas:

$$
\begin{aligned}
\Delta\mathbf{T}_{t \rightarrow t+1} &= \mathbf{T}_{t}^{-1}\mathbf{T}_{t+1}, \\
\Delta\mathbf{T}_{t+1 \rightarrow t+2} &= \mathbf{T}_{t+1}^{-1}\mathbf{T}_{t+2}, \\
\Delta\mathbf{T}_{t+2 \rightarrow t+3} &= \mathbf{T}_{t+2}^{-1}\mathbf{T}_{t+3}.
\end{aligned}
$$

Chained deltas accumulate error and make the meaning of an action depend on earlier predictions. With a relative trajectory, the whole chunk has one stable reference frame.

It also means we must do real rigid-body math. Subtracting two axis-angle vectors is not a valid relative rotation. We convert the poses to homogeneous transforms, compute the relative transform in SE(3), and only then encode its rotation.

For SROI, the raw pose is a seven-dimensional vector:

```text
[x, y, z, wx, wy, wz, gripper]
```

The first six values are position and an axis-angle rotation vector in radians. Axis-angle is compact and convenient for storing poses, but it is not an ideal regression target: equivalent or nearby physical rotations can be separated by a discontinuity in the three-dimensional coordinates. Following the continuous 6D rotation idea introduced by Zhou et al. in [*On the Continuity of Rotation Representations in Neural Networks*](https://openaccess.thecvf.com/content_CVPR_2019/html/Zhou_On_the_Continuity_of_Rotation_Representations_in_Neural_Networks_CVPR_2019_paper.html), the policy instead sees a ten-dimensional relative action:

```text
[dx, dy, dz, r0, r1, r2, r3, r4, r5, gripper]
```

In our implementation, the six rotation values are the first two rows of the relative rotation matrix. They provide a smoother Euclidean target for the network, and a valid rotation matrix can be reconstructed by orthonormalizing the two rows and deriving the third. The paper introduces the general 6D representation; using rows here is simply our matrix convention.

The gripper is not part of the rigid-body transform. It is an independent one-dimensional actuator state, so we keep it as an absolute normalized value instead of making it relative to the current gripper opening. In our convention, `0` means closed and `1` means open.

## Model Training

Our implementation is available in the [`feat/relative-ee` branch of `lerobot-umi-relative-ee`](https://github.com/ZhenghaoFei/lerobot-umi-relative-ee/tree/feat/relative-ee). It stays close to LeRobot's normal training path: `LeRobotDataset` still loads an ordinary v3 dataset, and the standard ACT and π0.5 trainers are still used. The UMI-specific meaning lives at the boundary between the dataset and the policy.

Compared with official LeRobot, we changed four parts of that boundary:

1. A `use_relative_ee` policy option declares that the raw action is an absolute 7D EE pose, not a joint command.
2. The dataset sampler also fetches the preceding $W-1$ poses needed for the state history. With a 30-step horizon, a training sample contains `[t-W+1, ..., t-1, t, ..., t+29]`.
3. The processor derives a $W$-pose motion state and converts every target pose into a same-base relative action anchored at pose `t`.
4. The dataset factory computes new statistics over these transformed features. The raw dataset and its original 7D actions are not rewritten.

For a state window of $W$ poses, the processor turns

```text
[action[t-W+1], ..., action[t], ..., action[t+29]]  # absolute 7D
```

into

```text
image + 10W-dimensional relative state  →  30 × 10D relative action
```

The state is the flattened history

$$
s_t = \left[
T_t^{-1}T_{t-W+1},\;\ldots,\;T_t^{-1}T_{t-1},\;T_t^{-1}T_t
\right] \in \mathbb{R}^{10W},
$$

with each pose encoded as translation, rot6d, and gripper. The last pose is therefore the identity motion together with the current absolute gripper value. The action target is

$$
a_t = \left[T_t^{-1}T_t,\;T_t^{-1}T_{t+1},\;\ldots,\;T_t^{-1}T_{t+29}\right].
$$

All 30 targets share the same anchor.

This feature rewrite is important because a UMI dataset may not contain `observation.state` at all. During training, state is derived from a window of handheld poses. During deployment, the same processor receives EE poses obtained from robot forward kinematics. From the model's point of view, both become the same $10W$-dimensional motion state.

The shared processor and ACT integration support any $W \ge 2$, exposed as `policy.state_window`. The current π0.5 integration supports only $W=2$, so the ACT and π0.5 recipes below both use the two-pose, 20D state for a direct comparison.

### Statistics belong to the model-facing representation

Official LeRobot normally reads state and action statistics that describe the features stored in the dataset. That is not sufficient here: the stored action is absolute 7D axis-angle, while the policy consumes relative 10D rot6d. Reusing the raw statistics would normalize the wrong quantities even though every tensor shape looked valid.

Our dataset factory therefore performs the SE(3) conversion once over the training split and computes statistics from the resulting $10W$-dimensional states and 10D actions. Padded targets beyond an episode boundary are excluded. If an evaluation split is used, it receives the training statistics rather than statistics computed from evaluation episodes.

ACT uses min-max normalization for the transformed state and action. π0.5 keeps its usual quantile normalization, using the transformed `q01` and `q99`. The order is always:

```text
absolute 7D pose → relative 10D pose → normalize → policy
policy → unnormalize → absolute 7D pose
```

The processor configuration and transformed statistics are saved with every checkpoint. Loading a checkpoint for deployment therefore restores the same representation instead of relying on a second, handwritten implementation of the transform.

### Training ACT

ACT is a useful first model because an action chunk already has the shape of a short future EE trajectory. We did not change ACT's transformer or loss. We added the relative-EE configuration, requested the $W-1$ extra history poses, changed its inferred features from raw 7D action to $10W$-dimensional state and 10D action, and inserted the UMI processors around the model.

Our 30-step ResNet-50 ACT baseline can be trained with:

```bash
uv run examples/umi_relative_ee/train_umi_relative_ee.py \
  --dataset.repo_id=zfff/sroiv2_strawberry_picking_lab_1459_occlusion \
  --policy.type=act \
  --policy.use_relative_ee=true \
  --policy.state_window=2 \
  --policy.chunk_size=30 \
  --policy.n_action_steps=30 \
  --policy.vision_backbone=resnet50 \
  --policy.pretrained_backbone_weights=ResNet50_Weights.IMAGENET1K_V1 \
  --policy.use_vae=true \
  --policy.device=cuda \
  --batch_size=8 \
  --steps=500000 \
  --output_dir=outputs/train/act_sroi
```

The repository also contains the [full ACT training script](https://github.com/ZhenghaoFei/lerobot-umi-relative-ee/blob/feat/relative-ee/examples/umi_relative_ee/shell_scripts/train_act_umi_relative_ee.sh), including the optimizer and checkpoint settings used in our experiments.

![ACT relative EE action chunk projected onto the camera observation](assets/act-action-overlay.png)

*Figure 3. An ACT-predicted relative EE action chunk projected back into the camera view. The green point marks the chunk origin and the trajectory progresses toward the red endpoint.*

The overlay is also a useful representation test. A smooth image-space curve does not prove that the policy will succeed, but a curve with the wrong origin, direction, or rotation convention quickly exposes errors that a training loss will not.

### Fine-tuning π0.5

π0.5 uses exactly the same physical target as ACT: a 30-step trajectory of 10D relative EE actions. Its current relative-EE adapter fixes $W=2$, giving a 20D state. The policy-specific changes are in adaptation around the pretrained model. Its processor performs the relative transform before π0.5's tokenizer preparation and quantile normalization. The 20D state and 10D action are padded internally to π0.5's 32-dimensional interfaces; padded action dimensions are excluded from the loss, and predictions are sliced back to the ten physical channels before postprocessing.

Before putting the model on the robot, we inspect its predictions offline on held-out episodes that were not used for training. The three examples below show the learned π0.5 policy predicting action chunks from unseen validation observations. This does not test robot tracking or closed-loop recovery, but it is a useful check that the policy has learned the task geometry rather than only memorizing training trajectories.

<div align="center">
  <video controls muted loop playsinline preload="metadata" width="720">
    <source src="assets/pi05-offline-validation-episode-0.mp4" type="video/mp4">
    <a href="assets/pi05-offline-validation-episode-0.mp4">Download validation episode 0.</a>
  </video>
  <br><br>
  <video controls muted loop playsinline preload="metadata" width="720">
    <source src="assets/pi05-offline-validation-episode-1.mp4" type="video/mp4">
    <a href="assets/pi05-offline-validation-episode-1.mp4">Download validation episode 1.</a>
  </video>
  <br><br>
  <video controls muted loop playsinline preload="metadata" width="720">
    <source src="assets/pi05-offline-validation-episode-2.mp4" type="video/mp4">
    <a href="assets/pi05-offline-validation-episode-2.mp4">Download validation episode 2.</a>
  </video>
</div>

*Video 2. Offline π0.5 action predictions on three unseen validation episodes. These visualizations test the learned trajectory prediction independently of robot control and tracking.*

Task text is also part of the π0.5 observation, so the dataset's `"pick the strawberry"` description is used during fine-tuning and must be supplied consistently at deployment.

A compact LoRA fine-tuning command is:

```bash
uv run examples/umi_relative_ee/train_pi05_lora.py \
  --dataset.repo_id=zfff/sroiv2_strawberry_picking_lab_1459_occlusion \
  --policy.type=pi05 \
  --policy.pretrained_path=lerobot/pi05_base \
  --policy.use_relative_ee=true \
  --policy.chunk_size=30 \
  --policy.n_action_steps=30 \
  --policy.dtype=bfloat16 \
  --policy.gradient_checkpointing=true \
  --policy.device=cuda \
  --peft.method_type=LORA \
  --peft.r=16 \
  --peft.lora_alpha=16 \
  --batch_size=2 \
  --steps=50000 \
  --output_dir=outputs/train/pi05_lora_sroi
```

The [complete π0.5 LoRA script](https://github.com/ZhenghaoFei/lerobot-umi-relative-ee/blob/feat/relative-ee/examples/umi_relative_ee/shell_scripts/train_pi05_lora.sh) contains the learning-rate schedule and logging settings. We also provide a [split-rank LoRA recipe](https://github.com/ZhenghaoFei/lerobot-umi-relative-ee/blob/feat/relative-ee/examples/umi_relative_ee/shell_scripts/run_pi05_openpi_split_lora_umi.sh), which uses a larger rank for the Gemma action expert than for the PaliGemma backbone.

Do not reuse normalization statistics from LIBERO, DROID, or another robot embodiment. Even if the dimensionality matches, those values describe a different physical action space. It is also worth inspecting the ranges of the rot6d channels: relative rotations are often near identity, so several channels can have narrow distributions.

## Robot Deployment

Deployment closes the loop between the representation learned from the handheld device and the coordinate system of the physical robot. The policy should not receive predicted poses as its state. At every control tick, we read the Piper joint positions and use forward kinematics with the deployment URDF to recover the robot's actual EE pose:

```text
measured joints → FK → current absolute 7D EE pose
```

The current camera image, task text, and EE pose are passed through the processor saved with the checkpoint. The processor maintains the $W$-pose history, expresses it relative to the latest pose, and applies the same normalization used during training. ACT or π0.5 then predicts a chunk of 10D relative EE actions.

The saved postprocessor reverses that path. It unnormalizes the prediction, reconstructs each rot6d orientation, and composes the whole chunk with the EE pose at which the prediction was made:

$$
T_{\mathrm{absolute}}[k]
= T_{\mathrm{current}}\,T_{\mathrm{relative}}[k].
$$

The resulting 7D absolute EE targets are checked against workspace and step-size limits, converted to joint targets by inverse kinematics, and sent to the arm. The gripper channel bypasses the rigid-body transform and is sent to the gripper controller as an absolute opening command. Conceptually, the complete loop is:

```text
camera + measured joints
    → FK and state history
    → saved preprocessor
    → policy predicts a relative EE chunk
    → saved postprocessor
    → absolute EE targets
    → safety checks and IK
    → arm and gripper commands
```

The reference pose must remain attached to the chunk. In the synchronous implementation, the entire chunk is converted to absolute targets once and those targets are queued as-is. Reinterpreting each queued action against a newer EE pose would change the same-base trajectory. More advanced execution methods such as real-time chunking may merge or re-anchor overlapping predictions, but they must do so explicitly in SE(3).

The referenced repository includes a complete [synchronous Piper deployment example](https://github.com/ZhenghaoFei/lerobot-umi-relative-ee/blob/feat/relative-ee/examples/umi_relative_ee/deploy_umi_relative_ee_piper.py). After installing the Piper, RealSense, IK, and gripper dependencies, a checkpoint can be run with:

```bash
uv run examples/umi_relative_ee/deploy_umi_relative_ee_piper.py \
  --pretrained_path outputs/train/<run>/checkpoints/<step>/pretrained_model \
  --task "pick the strawberry" \
  --can_port can0 \
  --gripper_type external \
  --gripper_port /dev/ttyACM0 \
  --warm_start
```

The task argument is required for π0.5 because it is part of the model input. The script can also be run with `--dry_run` to test camera capture, checkpoint loading, preprocessing, inference, and trajectory visualization without commanding the arm.

On the robot side, the same URDF and EE target frame must be used for FK, IK, safety checks, and control. Between collection and deployment, we match the SROI camera placement and gripper geometry as closely as possible. This reduces visual and tool-frame mismatch, but the robot still introduces tracking error and latency. This is why arm quality matters: detached demonstrations describe the intended EE motion, not the deployment robot's dynamics. We use Piper because it can track the Cartesian trajectory more faithfully than a low-cost servo arm with substantial backlash, compliance, or limited control bandwidth.

### A few checks before trusting a policy

Before looking at a loss curve, take one fixed sample through the whole representation:

```text
absolute 7D pose
  → relative 10D rot6d
  → valid rotation matrix
  → absolute 7D pose
```

The reconstructed pose should match the original in translation and geodesic rotation error, and the gripper should be unchanged. Then verify that the statistics were computed after the relative transform, that padded episode-end actions did not enter those statistics or the loss, and that all normalized values are finite.

Those checks catch the failures we see most often: subtracting axis-angle vectors, chaining relative predictions, using inconsistent gripper ranges, allowing the moving gripper to dominate SLAM, or letting stale state history leak into the processor.

For us, the main lesson was that robot-free collection does not end at dataset conversion. The action interface has to survive the entire trip from a person's hand to the robot controller. We store a clean absolute trajectory, convert it to a same-base relative trajectory at the policy boundary, compute statistics in that final space, and reconstruct absolute targets only after the robot's current EE pose is known.

With that contract in place, ACT and π0.5 can share one LeRobot dataset and one physical action definition while keeping their own normalization and model interfaces. Without it, even a good training curve says very little about what the arm will do.

### A final deployment example

The video below shows the LoRA-fine-tuned π0.5 policy running on Piper while the robot is deliberately disturbed. The motion remains smooth, the end effector approaches the strawberry picking point correctly, and the closed-loop policy adjusts after intervention instead of simply replaying a fixed trajectory.

<div align="center">
  <video controls playsinline preload="metadata" width="420">
    <source src="assets/pi0.5_umi_lora_fintuned_picking_strawberry_playwith_robot-web.mp4" type="video/mp4">
    <a href="assets/pi0.5_umi_lora_fintuned_picking_strawberry_playwith_robot-web.mp4">Download the π0.5 Piper deployment video.</a>
  </video>
</div>

*Video 3. A UMI-trained, LoRA-fine-tuned π0.5 policy controlling Piper during strawberry picking. Manual intervention demonstrates that the policy continues to respond to the current observation and robot state.*

## Further reading

- [SROI V2 project](https://agroboticsresearch.github.io/sroi_v2/)
- [SROI datasets](https://agroboticsresearch.github.io/sroi_datasets/)
- [LeRobot action representations](https://huggingface.co/docs/lerobot/main/en/action_representations)
- [Universal Manipulation Interface](https://arxiv.org/html/2402.10329)
- [Fine-Tuning π0.5 with UMI](https://armstrongrobotics.substack.com/p/fine-tuning-pi05-with-umi-the-promise)
- [OpenPI](https://github.com/Physical-Intelligence/openpi)
