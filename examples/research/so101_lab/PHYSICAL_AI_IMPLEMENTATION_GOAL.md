# SO101 Physical AI Implementation Goal

このメモは、SO101 Lab の実機データ収集を「研究基盤」としてどう使うかを固定するためのものです。ここでいう最終的な実装目標は、`object_target_grasp` を解ける SO101 の target-conditioned grasp policy を作ることです。

## この基盤は何を目指すか

この基盤は、まず public dataset を観察し、次に self pilot data を収集して schema をそろえ、最後に `object_target_grasp` を実機で解ける方針へ進むための土台です。単なる demo 集ではなく、`target_label` を見て「どの物体を掴むか」を決め、その対象を grasp して少し持ち上げるところまでを研究対象にします。

## この基盤は何を目指さないか

この基盤は、汎用的な pick-and-place benchmark を一気に完成させることを狙いません。`bin insertion` や高度な長距離 transport、複雑な grasp family の完全網羅は当面の主目的ではありません。また、`gripper.pos` を含むかどうかだけでデータの価値を判断するのではなく、task objective と annotation の整合性を重視します。

## VLM / Policy / VLA / ACT / Diffusion Policy の位置づけ

VLM は、視覚から target object を選ぶための補助として使います。Policy は、実際にロボットへ出す action を決める関数です。VLA は、視覚と言語と action をつなぐ広い枠組みで、`object_target_grasp` のような target-conditioned task と相性がよいです。

ベースラインの主役は `ACT` に置きます。まずは学習と評価の挙動が読みやすい policy を優先し、そこから `Diffusion Policy` や VLA 系を拡張候補として比較します。

## public dataset の使い方

public dataset は、SO101 の motion prior と task schema を先に理解するために使います。特に `bursomi/so101_grasp_dataset` を primary motion prior pretrain として見て、`lerobot/svla_so101_pickplace` を secondary pickplace reference として扱います。ここでは「どういう grasp / lift / release の形があり得るか」を学び、self data の設計に反映します。

## self pilot data の使い方

self pilot data は、`simple_arm_only_reach_set_v1` から始まり、`object_present_arm_only_reach_set_v1`、`object_pregrasp_arm_only_reach_set_v1`、`object_grasp_minimal_trial_set_v1`、`object_lift_minimal_trial_set_v1`、`object_place_minimal_trial_set_v1` へ進む流れを指します。これらは本命 task の前段として、reach、object-present reach、pre-grasp、minimal grasp、minimal lift、minimal place を段階的に固めるためのデータです。

## 固定済み target-conditioned demo set

`object_target_grasp_v1_10demo_set` は、target-conditioned SO101 grasp policy の最初の固定 self demo set です。pen 5 本、white_box 5 本で、全 10 本が `target_lift_success` です。`target_label`、`distractor_labels`、`wrong_object_evaluation`、`visual_target_grasp_result` を記録し、fractional mid replay capture で grasp / close / lift の evidence を残します。

この set は ACT baseline の self adaptation / finetuning の入口として使います。単独で大規模学習や最終 benchmark claim をするものではありません。

## 本命 task: object_target_grasp

次に本気で解くべき main task は `object_target_grasp` です。ここでは target label を入力に含め、指定した object を選んで grasp し、少し lift できることを成功条件にします。評価では `target_grasp_success` と `target_lift_success` を中心に見て、`wrong_object_grasped`、`no_grasp`、`pushed_object`、`dropped_object`、`partial_contact` を失敗や境界事例として追跡します。

## baseline policy は ACT を優先する

最初の baseline policy は `ACT` を優先します。理由は、研究の初期段階で比較しやすく、データスキーマとの対応を追いやすいからです。ここで安定した最小ラインを作ってから、必要に応じてより表現力の高い policy に広げます。

## Diffusion Policy / VLA は拡張候補

`Diffusion Policy` は、将来的により滑らかな action generation を試したいときの候補です。VLA 系は、target selection や language conditioned behavior を強めたいときの拡張候補です。ただし、どちらも `ACT` の baseline が研究上の比較起点になるように扱います。

## 最低限の研究可能ライン

最低限の研究可能ラインは、次の 5 つがそろうことです。

1. public / self dataset の schema alignment が取れていること
2. `object_target_grasp` の self data collection ができること
3. `ACT` baseline training が回ること
4. real SO101 rollout evaluation ができること
5. `target_grasp_success`、`wrong_object_grasped`、`no_grasp`、`drop` を評価できること

ここまでそろって初めて、実験の再現性と比較可能性がある研究基盤だと言えます。

## 今後の milestones

今後の milestones は次の順番で進めます。

1. public / self dataset schema alignment
2. `object_target_grasp` self dataset collection
3. `ACT` baseline training
4. real robot rollout evaluation
5. VLM / detector-based target selection integration

この順番を崩さずに進めることで、データ収集の意味が曖昧にならないようにします。
