env: flux_env

生成正则化样本：
python data/regularization_images_gen.py \
--prompt "a photo of a silver truck" \
--num_images 150 \
--output_dir "silver-truck-regu" \
--model_path "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/Dreambooth-Stable-Diffusion/models/sd15/v1-5-pruned-emaonly.ckpt"

训练命令行：
python "main.py" \
--project_name "SilverTruck" \
--training_model "models/sd15/v1-5-pruned-emaonly.ckpt" \
--regularization_images "data/silver-truck-regu" \
--training_images "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/train_adapter_images/2024_07_18_11_51_25/" \
--max_training_steps 1800 \
--class_word "silver truck" \
--token "sks" \
--flip_p 0 \
--learning_rate 1.5e-06 \
--save_every_x_steps 500


推理命令行：
python stable_txt2img.py \
--ddim_eta 0.0 \
--n_samples 5 \
--n_iter 1 \
--scale 11 \
--ddim_steps 50  \
--ckpt "models/sd15/v1-5-pruned-emaonly.ckpt" \
--prompt "A silver truck is running in a rainy day"

