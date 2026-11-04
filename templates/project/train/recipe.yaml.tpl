# LLaMA-Factory 配方：工程内唯一的训练参数来源。
# 路径全部相对工程根（契约 G3）；由 ftflow 按 Spec 生成，手改会在 regenerate 时出 diff。
model_name_or_path: {{RECIPE_MODEL}}
stage: {{RECIPE_STAGE}}
do_train: true
dataset_dir: datasets/validated
dataset: train
eval_dataset: valid
cutoff_len: {{RECIPE_CUTOFF_LEN}}
per_device_train_batch_size: {{RECIPE_BATCH_SIZE}}
gradient_accumulation_steps: {{RECIPE_GRAD_ACCUM}}
learning_rate: {{RECIPE_LR}}
num_train_epochs: {{RECIPE_EPOCHS}}
output_dir: artifacts/adapters
logging_steps: 1
save_steps: 50
finetuning_type: {{RECIPE_FINETUNING_TYPE}}
{{RECIPE_EXTRA}}
