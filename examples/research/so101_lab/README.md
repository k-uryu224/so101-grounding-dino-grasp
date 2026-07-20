# SO101 Lab Template

This template is a small starting point for SO-ARM101 research work in LeRobot.

Primary research path:

```text
leader-follower teleoperation
-> record
-> replay / evaluate
-> dataset / policy
```

Hand-crafted `relative_delta` / `command_scale` / custom absolute-target motions remain in this folder only for baseline checks and diagnostics. They are no longer the main research path.

Recommended flow:

```bash
uv run scripts/init_so101_lab.py --out configs/so101_lab/baseline.json
uv run scripts/run_so101_lab.py --config configs/so101_lab/baseline.json
```

Replay wrapper flow:

```bash
uv run scripts/init_so101_lab.py --template replay_episode --out configs/so101_lab/replay_episode.json --force
uv run scripts/run_so101_lab.py --config configs/so101_lab/replay_episode.json --run-id replay-episode-1
```

For the downstream Physical AI implementation target, see [PHYSICAL_AI_IMPLEMENTATION_GOAL.md](PHYSICAL_AI_IMPLEMENTATION_GOAL.md).

このメモには、`object_target_grasp` を最終実装目標としてどう位置づけるか、`ACT` を baseline policy に置く理由、public dataset と self pilot data の役割分担がまとまっています。

SO101 Foundation Fit の audit を見るときは、次を実行してください。

```bash
uv run scripts/audit_so101_foundation_fit.py
```

生成物は `results/so101_lab/foundation_fit_audit/` に保存され、`so101_foundation_fit_audit.csv`、`so101_foundation_fit_audit.json`、`README.md` を確認できます。

For a gripper-focused scaffold:

```bash
uv run scripts/init_so101_lab.py --template grasp_check --enable-camera --out configs/so101_lab/grasp_check.json
uv run scripts/run_so101_lab.py --config configs/so101_lab/grasp_check.json
```

Recommended preflight before any real motion:

```bash
uv run scripts/scan_cameras.py --max-index 4 --save-preview true --out-dir results/camera_scan_live
uv run scripts/test_robot_connection.py --robot-backend lerobot --enable-robot --robot-port /dev/cu.YOUR_PORT --robot-id so101_follower --calibrate-on-connect false --print-calibration-info true
```

LeRobot CLI status in this checkout:

- `uv run lerobot-teleoperate --help` works
- `uv run lerobot-record --help` currently raises an ImportError until the `dataset` extra is installed
- `uv run lerobot-replay --help` currently raises an ImportError until the `dataset` extra is installed
- The SO101 Lab replay wrapper stores replay stdout/stderr so those dependency failures are still captured in the run directory

The generated config is designed for `dryrun` first.

To switch to the real robot:

1. Set `robot.backend` to `lerobot`
2. Set `robot.enable_robot` to `true`
3. Fill `robot.robot_port`
4. Optionally enable a camera and keep results under `results/so101_lab/`
5. Tune `robot.gripper_open_value` and `robot.gripper_closed_value` before using `open_gripper` / `close_gripper`

Do not treat the repository defaults as hardware-validated values. Camera placement, `motion_pixel_threshold`, and gripper values must be checked on the actual robot.

Tracked files:

- `configs/so101_lab/*.json`
- `examples/research/so101_lab/README.md`

Generated files:

- `results/so101_lab/<experiment_name>/<run_id>/config.json`
- `results/so101_lab/<experiment_name>/<run_id>/captures/*`
- `results/so101_lab/<experiment_name>/<run_id>/logs/steps.csv`
- `results/so101_lab/<experiment_name>/<run_id>/logs/summary.json`
- `results/so101_lab/<experiment_name>/<run_id>/replay/stdout.txt`
- `results/so101_lab/<experiment_name>/<run_id>/replay/stderr.txt`

Teleop / record / replay for SO101:

1. Find ports

```bash
uv run lerobot-find-port
```

2. Teleoperate

```bash
uv run lerobot-teleoperate \
  --robot.type=so101_follower \
  --robot.port=<FOLLOWER_PORT> \
  --robot.id=so101_follower \
  --robot.skip_motor_check=true \
  --teleop.type=so101_leader \
  --teleop.port=<LEADER_PORT> \
  --teleop.id=so101_leader
```

3. Record

```bash
uv sync --locked --extra dataset
uv run lerobot-record \
  --robot.type=so101_follower \
  --robot.port=<FOLLOWER_PORT> \
  --robot.id=so101_follower \
  --teleop.type=so101_leader \
  --teleop.port=<LEADER_PORT> \
  --teleop.id=so101_leader \
  --dataset.repo_id=<USER_OR_ORG>/<DATASET_NAME> \
  --dataset.num_episodes=1 \
  --dataset.single_task="arm-only reach"
```

4. Replay

```bash
uv run lerobot-replay \
  --robot.type=so101_follower \
  --robot.port=<FOLLOWER_PORT> \
  --robot.id=so101_follower \
  --robot.skip_motor_check=true \
  --dataset.repo_id=<USER_OR_ORG>/<DATASET_NAME> \
  --dataset.episode=0
```

5. Lab wrapper replay

```bash
uv run scripts/run_so101_lab.py \
  --config configs/so101_lab/replay_episode.json \
  --run-id replay-episode-1
```

Replay notes:

- `lerobot-replay` expects `--dataset.repo_id` and `--dataset.episode`
- Optional `--dataset.root` points to a local dataset root; if omitted, LeRobot uses its default dataset cache location
- Keep `robot.id` consistent across teleop, record, replay, and the lab wrapper so the same calibration file is used
- The replay wrapper currently records wrapper-level before/after captures, stdout/stderr, observation before/after, and summary metadata
- If gripper motor 6 is unavailable, keep replay to arm-only / move-only episodes and set `robot.skip_motor_check=true`
- Do not use grasp / close replay until motor 6 is restored

Accepted baseline demonstrations:

- `simple_arm_only_reach_135705`
- Dataset repo: `k-uryu/so101-arm-only-reach-simple-20260618-135705`
- Dataset root: `results/lerobot_datasets/so101-arm-only-reach-simple-20260618-135705`
- Episode: `0`
- Wrapper run id: `replay-simple-arm-only-reach-135705-1`
- Baseline metadata: `configs/so101_lab/baselines/simple_arm_only_reach_135705.json`
- Wrapper run metadata: `results/so101_lab/so101_replay_episode/replay-simple-arm-only-reach-135705-1/logs/episode_metadata.json`
- Status: `accepted / success`
- This is an arm-only reach baseline, not a grasp demo and not a gripper-control demo
- The dataset schema may still contain `gripper.pos`, but gripper motion is not part of the task objective for this baseline
- For arm-only experiments, check `summary.json` for `replay_arm_only`, `replay_excluded_action_keys`, and `replay_action_filter_enforced`
- In the current wrapper, `gripper.pos` exclusion is recorded as arm-only metadata; it is not enforced inside the `lerobot-replay` subprocess path

Episode quality table:

```bash
uv run scripts/summarize_so101_episodes.py
```

- This writes `results/so101_lab/episode_quality_table.csv` and `results/so101_lab/episode_quality_table.json`
- Accepted baselines from `configs/so101_lab/baselines/*.json` are listed first so the current reference demos stay at the top
- Use the accepted row for `simple_arm_only_reach_135705` as the current arm-only reach reference
- If a dataset schema still contains `gripper.pos`, confirm that the row keeps `replay_gripper_action_is_task_objective=false` for arm-only runs
- If the gripper filter is metadata-only, confirm `replay_action_filter_enforced=false`

`object_target_grasp` の metadata:

- `object_target_grasp` は target object を指定して掴む task です
- `target_condition` には `target_label`、`target_instruction`、`distractor_labels`、`target_condition_type`、`multi_object_scene`、`wrong_object_evaluation`、`note` を入れます
- `summary.json` と episode quality table では `target_condition_enabled`、`target_label`、`target_instruction`、`target_condition_type`、`distractor_labels_json`、`multi_object_scene`、`wrong_object_evaluation`、`target_condition_note` を確認してください
- `visual_target_grasp_result` は `target_lift_success`、`target_grasp_success_no_lift`、`wrong_object_grasped`、`no_grasp` などの human annotation 用です
- `target_grasp_quality_note` には、target と distractor の見え方や grasp / lift の evidence を日本語で短く残すと後で見返しやすいです
- `fractional_replay_time` の mid replay capture は grasp / close / lift の evidence を残すために使います

`simple_arm_only_reach_set_v1`

- This set contains 4 usable arm-only reach episodes: 1 accepted baseline plus 3 additional usable episodes
- Every episode in this set completed `record`, standalone `lerobot-replay`, SO101 Lab wrapper replay, artifact saving, and quality-table registration
- This set is for arm-only reach only. It is not a grasp dataset and not a gripper-control dataset
- `gripper.pos` can still appear in the action schema, but it is not part of the task objective for this set
- `replay_action_filter_enforced=false` means the current wrapper only records the requested gripper exclusion as metadata; the subprocess `lerobot-replay` path does not enforce it yet

ACT baseline training readiness audit:

```bash
uv run scripts/audit_so101_act_readiness.py
```

- 生成物は `results/so101_lab/act_readiness_audit/so101_act_readiness_audit.csv`、`results/so101_lab/act_readiness_audit/so101_act_readiness_audit.json`、`results/so101_lab/act_readiness_audit/README.md` です
- `bursomi/so101_grasp_dataset` は ACT pretraining に有用ですが、target-conditioned grasp には target condition と object identity が足りません
- `lerobot/svla_so101_pickplace` は secondary pick-place reference として有用ですが、robot_type の違いと target condition の不足に注意が必要です
- `simple_arm_only_reach_set_v1` などの self pilot data は実機基盤確認や warm-start には使えますが、本命の ACT training data ではありません
- `object_target_grasp_v1_10demo_set` は main self finetune / eval data の最初の固定 self demo set です
- 10 本の内訳は pen 5 本、white_box 5 本で、全 10 本が `target_lift_success` です
- `object_target_grasp_v1` は task spec として残しつつ、実際の self demo set は `object_target_grasp_v1_10demo_set` で固定します
- ACT に入れる前には action name mapping、camera name mapping、task instruction mapping、quality filter、train/val split を確認してください
- merged dataset には `observation.environment_state` を `observation.state` のコピーとして追加し、ACT の state input としてそのまま読めるようにしています

ACT dataset prep audit:

```bash
uv run scripts/audit_so101_act_dataset_prep.py
```

- `object_target_grasp_v1_10demo_set` を ACT training に入れる前に確認する dry-run です
- dataset path / action key / observation key / camera key / target metadata / split を静的に点検します
- validation では `has_observation_environment_state` と `act_state_input_compatible` も確認します
- 生成物は `results/so101_lab/act_dataset_prep_audit/object_target_grasp_v1_10demo_act_dataset_prep_audit.csv`、`results/so101_lab/act_dataset_prep_audit/object_target_grasp_v1_10demo_act_dataset_prep_audit.json`、`results/so101_lab/act_dataset_prep_audit/README.md` です

ACT smoke train:

- `object_target_grasp_v1_10demo_set` は ACT full training の前に smoke train config で確認します
- smoke train は本学習ではなく、dataset loading / mapping / minimal train loop startup を確認するためのものです
- `lerobot-train` の entrypoint は `./.venv/bin/lerobot-train` を primary にして確認します
- help は `results/so101_lab/act_smoke_train/lerobot_train_help_direct_venv.txt` に保存しています
- smoke command candidate は primary と optional の 2 本です。primary は `--dataset.episodes` を外した形で、`--policy.push_to_hub=false`、`--steps=10`、`--batch_size=2`、`--save_freq=10`、`--wandb.enable=false` を使います
- zsh では `--dataset.episodes=[0,1,2,3,4,5,6,7,8,9]` が glob と解釈されるので、optional を使う場合は必ず `'--dataset.episodes=[0,1,2,3,4,5,6,7,8,9]'` のようにクオートしてください
- smoke 成功記録は `results/so101_lab/act_smoke_train/object_target_grasp_v1_10demo_act_smoke_result.json` に保存しています
- checkpoint は `results/so101_lab/act_smoke_train/object_target_grasp_v1_10demo_act_smoke_run/checkpoints/000010/pretrained_model/model.safetensors` です
- 次の必要ステップは `record_smoke_result` です

ACT 200 step checkpoint validation:

- `object_target_grasp_v1_10demo_set` について、cicero サーバで 200 step の ACT training を走らせ、その checkpoint を Mac に回収して `ACTPolicy.from_pretrained` と dummy inference まで確認した記録があります
- 結果は `results/so101_lab/act_train/object_target_grasp_v1_10demo_act_200step_result.json` と `results/so101_lab/act_train/object_target_grasp_v1_10demo_act_200step_result.md` に残しています
- チェック用 script は `scripts/check_so101_act_policy_checkpoint.py` です
- この checkpoint は性能主張ではなく、cicero training / checkpoint return / Mac policy load / dummy inference の再現性証跡として扱ってください
- `ACTPolicy` には `observation.state` と `observation.environment_state` が入力として残り、`action` が出力になります

ACT rollout safety dry-run:

- 実機 rollout dry-run では policy load / robot connection / context creation までは成功しました
- 現在の blocker は real robot observation に `observation.environment_state` が無いことです
- training dataset では `observation.environment_state` を `observation.state` から追加済みですが、rollout 側にも同じ補完 adapter が必要です
- sentry の episode duration は `dataset.episode_time_s` を使うように更新しました
- safety rollout config は `dataset.episode_time_s=10`、`dataset.num_episodes=1`、`dataset.push_to_hub=false` です
- `dataset.root` は wrapper script でタイムスタンプ付きの一意なパスに解決されます
- `results/so101_lab/rollouts/README.md` に safety dry-run の状態を残しています
- 実機評価はまだ性能評価ではなく safety dry-run 段階です

Merged dataset preparation:

- `object_target_grasp_v1_10demo_set` を ACT に入れる前に、`results/so101_lab/merged_dataset_prep/` の `merged_dataset_prep` dry-run で確認します
- これは full training ではなく、merged dataset の準備方針、train / val split、metadata carryover、mapping を静的に確認するためのものです
- 実行例は `uv run scripts/prepare_so101_merged_dataset.py --dry-run` です
- 生成物は `results/so101_lab/merged_dataset_prep/object_target_grasp_v1_10demo_merged_dataset_plan.json`、`results/so101_lab/merged_dataset_prep/object_target_grasp_v1_10demo_merged_dataset_plan.md`、`results/so101_lab/merged_dataset_prep/README.md` です
- merged dataset はあくまで準備段階であり、実際の training data export や本学習はここでは行いません

| role | dataset repo_id | dataset root | episode | wrapper run_id | overall_status | motion_verification_status | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| accepted baseline | `k-uryu/so101-arm-only-reach-simple-20260618-135705` | `results/lerobot_datasets/so101-arm-only-reach-simple-20260618-135705` | `0` | `replay-simple-arm-only-reach-135705-1` | `success` | `passed` | first accepted baseline |
| additional usable | `k-uryu/so101-arm-only-reach-simple-20260618-143604` | `results/lerobot_datasets/so101-arm-only-reach-simple-20260618-143604` | `0` | `replay-simple-arm-only-reach-143604-1` | `success` | `passed` | usable set member |
| additional usable | `k-uryu/so101-arm-only-reach-simple-20260618-144454` | `results/lerobot_datasets/so101-arm-only-reach-simple-20260618-144454` | `0` | `replay-simple-arm-only-reach-144454-1` | `success` | `passed` | usable set member |
| additional usable | `k-uryu/so101-arm-only-reach-simple-20260618-144744` | `results/lerobot_datasets/so101-arm-only-reach-simple-20260618-144744` | `0` | `replay-simple-arm-only-reach-144744-1` | `success` | `passed` | wrapper summary kept `success`, but `camera_motion_verified_steps=0` and `camera_motion_unverified_steps=1`; standalone replay review still looked usable |

`object_present_arm_only_reach_set_v1`

- This set contains 3 adopted usable episodes for object-present arm-only reach
- Every adopted episode in this set completed `record`, standalone `lerobot-replay`, SO101 Lab wrapper replay, artifact saving, and quality-table registration
- This set is object-present, arm-only, no-touch, no-grasp, and no-gripper-use
- The visible object is part of the scene and is used as the reach target, but touching, pushing, grasping, and gripper use are not part of the task objective
- This set must not be mixed with `simple_arm_only_reach_set_v1`: the simple set is object-agnostic arm-only reach, while this set is object-present reach without contact
- `gripper.pos` can still appear in the action schema, but it is not part of the task objective for this set
- `replay_action_filter_enforced=false` means the current wrapper only records the requested gripper exclusion as metadata; the subprocess `lerobot-replay` path does not enforce it yet
- `replay-object-present-arm-only-reach-150150-1` was superseded by `replay-object-present-arm-only-reach-150150-2` because the earlier wrapper run was created before object metadata was corrected and recorded `object_present=false`

| role | dataset repo_id | dataset root | episode | wrapper run_id | overall_status | motion_verification_status | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| adopted usable | `k-uryu/so101-object-present-arm-only-reach-20260618-150150` | `results/lerobot_datasets/so101-object-present-arm-only-reach-20260618-150150` | `0` | `replay-object-present-arm-only-reach-150150-2` | `success` | `passed` | adopted run; `150150-1` is superseded |
| adopted usable | `k-uryu/so101-object-present-arm-only-reach-20260618-151024` | `results/lerobot_datasets/so101-object-present-arm-only-reach-20260618-151024` | `0` | `replay-object-present-arm-only-reach-151024-1` | `success` | `passed` | usable set member |
| adopted usable | `k-uryu/so101-object-present-arm-only-reach-20260618-151318` | `results/lerobot_datasets/so101-object-present-arm-only-reach-20260618-151318` | `0` | `replay-object-present-arm-only-reach-151318-1` | `success` | `passed` | usable set member |

`object_pregrasp_arm_only_reach_set_v1`

- This set contains 3 adopted usable episodes for object-present pre-grasp arm-only reach
- Every adopted episode in this set completed `record`, standalone `lerobot-replay`, SO101 Lab wrapper replay, artifact saving, and quality-table registration
- This set is object-present, arm-only, open-gripper, pre-grasp only, no-touch, no-grasp, and no-gripper-close
- `pre_grasp.enabled=true` marks this as a pre-grasp set. `pre_grasp.gripper_expected_state=open`, `pre_grasp.gripper_close_intended=false`, `pre_grasp.grasp_intended=false`, and `pre_grasp.contact_intended=false`
- `gripper.pos` can still appear in the action schema, but it is not part of the task objective for this set
- `replay_action_filter_enforced=false` means the current wrapper only records the requested gripper exclusion as metadata; the subprocess `lerobot-replay` path does not enforce it yet
- The current camera setup is overhead only. That is enough to confirm reach and pre-grasp trajectory, but not enough to prove fine contact, fingertip distance, or grasp evidence. Add a wrist or hand camera before collecting grasp datasets

| role | dataset repo_id | dataset root | episode | wrapper run_id | overall_status | motion_verification_status | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| adopted usable | `k-uryu/so101-object-pregrasp-arm-only-reach-20260618-154528` | `results/lerobot_datasets/so101-object-pregrasp-arm-only-reach-20260618-154528` | `0` | `replay-object-pregrasp-arm-only-reach-154528-1` | `success` | `passed` | adopted run |
| adopted usable | `k-uryu/so101-object-pregrasp-arm-only-reach-20260618-155114` | `results/lerobot_datasets/so101-object-pregrasp-arm-only-reach-20260618-155114` | `0` | `replay-object-pregrasp-arm-only-reach-155114-1` | `success` | `passed` | adopted run |
| adopted usable | `k-uryu/so101-object-pregrasp-arm-only-reach-20260618-155412` | `results/lerobot_datasets/so101-object-pregrasp-arm-only-reach-20260618-155412` | `0` | `replay-object-pregrasp-arm-only-reach-155412-1` | `success` | `passed` | adopted run |

`object_grasp_minimal_trial_set_v1`

- この set は object ありの minimal grasp trial です。`close + brief hold` までを対象にし、`lift` / `place` / `bin insertion` は intended ではありません
- 3 本とも `grasp_success` と目視判定した usable trial です
- `141615` は物体を挟めており、brief hold まで確認できています
- `142111` は grasp 成功ですが、一部の camera artifact に white clipping / overexposure が残っています
- `142527` は照明変更後に収集し、白飛びが改善しています
- これは pick-and-place dataset ではなく、研究用の minimal grasp trial dataset です
- 直前の `object_pregrasp_arm_only_reach_set_v1` から、open-gripper pre-grasp から grasp / close / brief hold へ進んだ set として扱います
- multi-camera artifact は wrist / overhead の両方で保存されます。wrist は gripper と物体の近接・把持状態の確認用、overhead は全体位置と物体移動の確認用です
- `captures/scene_before_run.png` などの root 配下 artifact は primary camera である wrist の mirror として扱います

| role | dataset repo_id | dataset root | episode | wrapper run_id | overall_status | motion_verification_status | visual_grasp_result | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adopted usable | `k-uryu/so101-object-grasp-minimal-trial-20260619-141615` | `results/lerobot_datasets/so101-object-grasp-minimal-trial-20260619-141615` | `0` | `replay-object-grasp-minimal-trial-141615-multicam-1` | `success` | `passed` | `grasp_success` | 物体を挟めており、brief hold できている |
| adopted usable | `k-uryu/so101-object-grasp-minimal-trial-20260619-142111` | `results/lerobot_datasets/so101-object-grasp-minimal-trial-20260619-142111` | `0` | `replay-object-grasp-minimal-trial-142111-multicam-1` | `success` | `passed` | `grasp_success` | 一部の camera artifact に white clipping / overexposure が見られる |
| adopted usable | `k-uryu/so101-object-grasp-minimal-trial-20260619-142527` | `results/lerobot_datasets/so101-object-grasp-minimal-trial-20260619-142527` | `0` | `replay-object-grasp-minimal-trial-142527-multicam-1` | `success` | `passed` | `grasp_success` | 照明変更後に収集し、白飛びが改善している |

`object_lift_minimal_trial_set_v1`

- この set は object ありの minimal lift trial です。`close + small lift + lifted hold` までを対象にし、`place` / `bin insertion` は intended ではありません
- 3 本とも `lift_success` 系として扱う usable trial です
- `143659` は実機目視では lift を確認しましたが、after artifact は下ろした後の状態で、持ち上げ状態の hold は artifact では確認できません
- `144213` は `lift_success` で、持ち上げ状態を artifact でも確認できています
- `144644` は `lift_success_tilted_hold` で、持ち上げと保持は確認できましたが、保持中にやや傾きが見られます
- これは pick-and-place dataset ではなく、研究用の minimal lift trial dataset です
- 直前の `object_grasp_minimal_trial_set_v1` から、grasp / close / brief hold に加えて minimal lift へ進んだ set として扱います
- multi-camera artifact は wrist / overhead の両方で保存されます。wrist は gripper と物体の近接・把持・持ち上げ状態の確認用、overhead は全体位置・物体の移動・持ち上げ状態の確認用です
- `captures/scene_before_run.png` などの root 配下 artifact は primary camera である wrist の mirror として扱います

| role | dataset repo_id | dataset root | episode | wrapper run_id | overall_status | motion_verification_status | visual_lift_result | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adopted usable | `k-uryu/so101-object-lift-minimal-trial-20260619-143659` | `results/lerobot_datasets/so101-object-lift-minimal-trial-20260619-143659` | `0` | `replay-object-lift-minimal-trial-143659-multicam-1` | `success` | `passed` | `lift_observed_hold_unverified` | 実機目視では物体の持ち上げを確認したが、after artifact は下ろした後の状態だったため、持ち上げ状態での brief hold は artifact では確認できない |
| adopted usable | `k-uryu/so101-object-lift-minimal-trial-20260619-144213` | `results/lerobot_datasets/so101-object-lift-minimal-trial-20260619-144213` | `0` | `replay-object-lift-minimal-trial-144213-multicam-1` | `success` | `passed` | `lift_success` | 物体を持ち上げ、持ち上げ状態を after artifact でも確認できている |
| adopted usable | `k-uryu/so101-object-lift-minimal-trial-20260619-144644` | `results/lerobot_datasets/so101-object-lift-minimal-trial-20260619-144644` | `0` | `replay-object-lift-minimal-trial-144644-multicam-1` | `success` | `passed` | `lift_success_tilted_hold` | 物体を持ち上げて保持できたが、保持中にやや傾きが見られる |

`object_place_minimal_trial_set_v1`

- この set は object ありの minimal place trial です。`close + small lift + short transport + nearby place + release` までを対象にし、`bin insertion` は intended ではありません
- 3 本の episode を usable trial として固定します
- `145719` は before/after artifact では物体移動は確認できますが、grasp / lift / transport / release の中間工程は artifact 上では弱いです
- `151830` は wrapper と mid replay capture は成功していますが、mid frames が replay 前半に寄っており、transport / release の evidence は限定的です
- `152437` は minimal place 成功として扱いますが、mid replay capture は replay 前半に寄りやすく、release までの時系列 evidence はまだ弱いです
- これは full pick-and-place benchmark ではなく、研究用の minimal place trial dataset です
- 直前の `object_lift_minimal_trial_set_v1` から、small lift / short transport / nearby place / open / release へ進んだ set として扱います
- multi-camera artifact は wrist / overhead の両方で保存されます。wrist は gripper と物体の近接、把持、transport、release の確認用、overhead は全体位置と place の確認用です
- `captures/scene_before_run.png` などの root 配下 artifact は primary camera である wrist の mirror として扱います
- `mid_replay_capture` は有効ですが、現状は replay 前半に寄りやすく、place / release の厳密な時系列 evidence としてはまだ弱いです

| role | dataset repo_id | dataset root | episode | wrapper run_id | overall_status | motion_verification_status | visual_place_result | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adopted usable | `k-uryu/so101-object-place-minimal-trial-20260619-145719` | `results/lerobot_datasets/so101-object-place-minimal-trial-20260619-145719` | `0` | `replay-object-place-minimal-trial-145719-multicam-mid-1` | `success` | `passed` | `place_partial_relocation_observed` | before/after artifact ではペンが別の場所へ移動したことは確認できるが、中間工程の evidence は弱い |
| adopted usable | `k-uryu/so101-object-place-minimal-trial-20260619-151830` | `results/lerobot_datasets/so101-object-place-minimal-trial-20260619-151830` | `0` | `replay-object-place-minimal-trial-151830-multicam-mid-1` | `success` | `passed` | `place_partial_weak_mid_evidence` | mid frames が replay 前半に寄っており、transport / release の evidence は限定的 |
| adopted usable | `k-uryu/so101-object-place-minimal-trial-20260619-152437` | `results/lerobot_datasets/so101-object-place-minimal-trial-20260619-152437` | `0` | `replay-object-place-minimal-trial-152437-multicam-mid-1` | `success` | `passed` | `place_success` | 物体を短距離で移動して置けているが、mid replay capture は前半寄りで release の時系列 evidence は弱い |

Camera verification:

- Each step can save `before`, `after`, `side_by_side`, and `diff` images
- `steps.csv` stores `estimated_pixel_displacement` and `motion_verification_passed`
- `steps.csv` also stores `motion_verification_reason` plus optional joint observations/deltas from the robot when available
- Set `camera.require_motion_detection=true` if you want the run to fail when expected motion is not visible
- Optional OpenCV tuning fields: `camera.auto_exposure`, `camera.exposure`, `camera.brightness`, `camera.contrast`, `camera.focus`, `camera.auto_focus`, `camera.warmup_frames`, `camera.capture_delay_sec`
- Check `summary.json -> camera_diagnostics_json` after every hardware run. Some OpenCV cameras ignore property writes; if a property shows up under `unsupported_properties`, treat the camera as "needs physical repositioning or driver-side tuning" rather than assuming the config took effect.

Summary fields:

- `summary.json` records the run id, robot id/type/port, camera settings, gripper target values, configured step count, and motion-verification counts
- `summary.json` also separates `execution_phase_success` from `cleanup_success`, and reports `motion_verification_status` plus `overall_status`
- For multi-camera replay, `summary.json` also records `camera_setup`, `primary_camera_role`, `primary_camera_index`, `camera_roles_json`, and `camera_artifacts_json`
- Use `overall_status=warning` when the run completed but stop/no-op rows still showed baseline settling

Multi-camera replay artifacts:

- Current real-camera assignment is `camera_0 = wrist / hand` and `camera_1 = overhead`
- For grasp and pre-grasp work, prefer the wrist camera as `primary_camera_role`
- Use the overhead camera for broader workspace position confirmation
- When `configs/so101_lab/replay_episode.json` includes `cameras`, the wrapper writes role-specific captures under `captures/wrist/` and `captures/overhead/`, and saves `scene_before_run.png`, `scene_after_run.png`, `00_replay_wrapper_side_by_side.png`, and `00_replay_wrapper_diff.png` for every enabled camera role
- The backward-compatible paths `captures/scene_before_run.png`, `captures/scene_after_run.png`, `captures/00_replay_wrapper_side_by_side.png`, and `captures/00_replay_wrapper_diff.png` remain, and they point to the primary camera
- Existing overhead-only datasets do not need to be recollected, but grasp datasets should use the wrist camera artifacts before you treat them as contact proof

Mid replay captures:

- For `object_target_grasp`, grasp / close / lift の中間工程は特に重要です
- `count=3` の evenly spaced capture だけでは、証拠が序盤や終盤に寄って弱い場合があります
- replay subprocess 開始直後には、初期位置戻しや準備動作が入る可能性があります
- `start_delay_s` を使うと、その区間を避けて mid capture を始められます
- `fractional_replay_time` を使うと、replay 時間の指定割合で capture できます
- 例: `start_delay_s=3.0`, `fractions=[0.20, 0.40, 0.60, 0.78, 0.92]`
- `capture_interval_s` で candidate capture の間隔を制御し、`max_candidates` と `timeout_s` で hang を防げます
- In multi-camera mode, the wrapper saves `captures/wrist/mid_replay_*.png` and `captures/overhead/mid_replay_*.png`
- The backward-compatible root paths `captures/mid_replay_*.png` remain, and they mirror the primary camera, currently `wrist`
- This is a time-based evidence capture, not a strict frame-synced replay video
- `summary.json` records `mid_replay_capture_enabled`, `mid_replay_capture_count`, `mid_replay_capture_timing`, `mid_replay_capture_fractions_json`, `mid_replay_capture_start_delay_s`, `mid_replay_capture_roles_json`, and `mid_replay_artifacts_json`

Example replay config fragment:

```json
{
  "mid_replay_capture": {
    "enabled": true,
    "count": 5,
    "timing": "fractional_replay_time",
    "fractions": [0.2, 0.4, 0.6, 0.78, 0.92],
    "start_delay_s": 3.0,
    "capture_interval_s": 0.5,
    "max_candidates": 30,
    "timeout_s": 40.0,
    "roles": ["wrist", "overhead"]
  }
}
```

Stop-only preflight guidance before `open_gripper`:

- The stop-only preflight is not a braking-performance test. On real hardware, the first run can include initial settling as the robot enters a controlled or holding state. Treat nonzero visual or joint displacement as baseline/settling unless unsafe motion is observed.
- Run `stop` at least twice with no hands or people in the frame
- Confirm the gripper tip and target workspace are both visible
- Record the normal `estimated_pixel_displacement` and joint delta baseline for stop/no-op
- Keep `open_gripper` blocked if `observation_delta_abs_max` is still above your chosen tolerance for stop/no-op, even when the camera check passes
- Do not use a higher `motion_pixel_threshold` as the only fix. If the diff image still shows exposure flicker, autofocus shifts, or human motion in frame, fix the camera setup first.
- Treat disconnect cleanup warnings as separate from motion verification, but do not ignore them
- Move to `open_gripper` only after the stop baseline is stable and explainable

Gripper-only templates:

- `uv run scripts/init_so101_lab.py --template gripper_open_only --enable-camera --out configs/so101_lab/gripper_open_only.json`
- `uv run scripts/init_so101_lab.py --template gripper_close_only --enable-camera --out configs/so101_lab/gripper_close_only.json`
- `uv run scripts/init_so101_lab.py --template gripper_open_close --enable-camera --out configs/so101_lab/gripper_open_close.json`
- These templates start with conservative `gripper_open_value` / `gripper_closed_value` defaults and avoid `forward`

Forward calibration templates:

- `uv run scripts/init_so101_lab.py --template forward_only --enable-camera --out configs/so101_lab/forward_only.json`
- `uv run scripts/init_so101_lab.py --template forward_calibration --enable-camera --out configs/so101_lab/forward_calibration.json`
- Forward steps can carry `command_scale` so one run can test `forward_small`, `forward_medium`, and `forward_candidate`
- `steps.csv` records `command_scale` and `command_payload_json`, and `summary.json` records `forward_command_scales_json`
- In the current workstation calibration, `command_scale=0.7` is the best grasp-check entry candidate; larger values such as `0.85` and `1.0` can hit safety clamping and stop scaling linearly

Targeted staged-approach templates:

- `uv run scripts/init_so101_lab.py --template approach_only --enable-camera --out configs/so101_lab/approach_only.json`
- `uv run scripts/init_so101_lab.py --template grasp_check_no_object_targeted --enable-camera --out configs/so101_lab/grasp_check_no_object_targeted.json`
- `uv run scripts/init_so101_lab.py --template grasp_check_object --enable-camera --out configs/so101_lab/grasp_check_object.json`
- `uv run scripts/init_so101_lab.py --template grasp_check_object_aggressive --enable-camera --out configs/so101_lab/grasp_check_object_aggressive.json`
- `uv run scripts/init_so101_lab.py --template grasp_check_object_aggressive_close --enable-camera --out configs/so101_lab/grasp_check_object_aggressive_close.json`
- `uv run scripts/init_so101_lab.py --template grasp_check_object_big_approach --enable-camera --out configs/so101_lab/grasp_check_object_big_approach.json`
- `uv run scripts/init_so101_lab.py --template grasp_check_object_big_approach_close --enable-camera --out configs/so101_lab/grasp_check_object_big_approach_close.json`
- `uv run scripts/init_so101_lab.py --template reach_object_absolute --out configs/so101_lab/reach_object_absolute.json`
- `uv run scripts/init_so101_lab.py --template reach_object_absolute_close --out configs/so101_lab/reach_object_absolute_close.json`
- `uv run scripts/init_so101_lab.py --template reach_object_absolute_move --out configs/so101_lab/reach_object_absolute_move.json`
- Prefer a staged approach such as `0.4 -> 0.7` over a single larger `forward` when you want a practical pregrasp position without touching safety clamping
- If the conservative staged approach barely moves relative to the object, switch to repeated medium-large stages such as `0.7 -> 0.7 -> 0.7 -> 0.7` and judge success by whether the gripper clearly reaches the object zone, not just by `motion_verification_passed=true`
- If repeated `0.7` stages still barely move, use a big-approach config with explicit `relative_deltas` and a larger per-step `max_relative_target`. Review the logged requested/clamped deltas before increasing further.
- If you want a quick visible demo or the relative-delta flow is too conservative, use `reach_object_absolute` instead. It sends absolute joint targets and is easier to reason about when you already know a good pose.
- If the gripper motor is unavailable, use `reach_object_absolute_move` to move only the arm joints and skip gripper torque checks.
- Keep the workspace empty. If you use a visual landmark, use a harmless marker only for reference and do not close the gripper on it
- For object-present runs, fill `object.description`, `object.placement_notes`, and set `object.operator_visual_check=true` only after a direct operator visual preflight confirms the approach path and close clearance are safe
- If direct operator visual confirmation is unavailable, do not run `grasp_check_object`

Recommended real-hardware progression:

1. stop-only baseline
2. gripper_open_only
3. gripper_close_only
4. gripper_open_close
5. forward_calibration
6. approach_only
7. grasp_check without object
8. grasp_check with object
9. quick absolute-target demo (`reach_object_absolute`)
10. gripper-free absolute demo (`reach_object_absolute_move`)
11. teleop / record an arm-only reach episode
12. replay the recorded episode directly with `lerobot-replay`
13. replay the same episode through the SO101 Lab wrapper

Object-present preflight notes:

- Treat `grasp_check_object` as blocked until the operator has directly confirmed that the chosen object is light, non-fragile, and safely inside the validated pregrasp region
- Record `object.operator_visual_notes` with a short note about object type, placement, and clearance observations
- The JSON summary stores `object_present`, `object_description`, `object_placement_notes`, `operator_visual_check_required`, `operator_visual_check`, and `operator_visual_notes` for later review
- Aggressive object-approach runs also store `aggressive_approach_enabled`, `approach_stage_count`, `approach_command_scales_json`, `operator_reached_target`, and `target_reached_notes`
- Big-approach runs also record per-step `requested_relative_deltas_json`, `command_max_relative_target`, `clamp_applied`, `clamped_relative_deltas_json`, and `command_payload_json`
- Absolute-target demo runs also record `requested_absolute_targets_json`, `clamped_absolute_targets_json`, and `command_payload_json`
- Replay-wrapper runs also record `replay_enabled`, `replay_source`, `replay_dataset_repo_id`, `replay_local_dataset_path`, `replay_episode_index`, `replay_stdout_path`, `replay_stderr_path`, `replay_return_code`, and `replay_command_json`

How to interpret disconnect cleanup errors:

- `execution_phase_success=true` with `cleanup_success=false` means the commanded step finished, but torque cleanup failed and needs operator review
- `disconnect_error` stores the cleanup failure separately from the main step result
- Review both `error_message` and `disconnect_error` before deciding whether the run is safe to repeat
