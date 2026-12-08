Below, I provide detailed instructions to reproduce the experiments of the proposed method.

## 1. Environment setup

The experiments were conducted using a Conda virtual environment. To create the environment, please run:

```bash
conda env create -f environment.yml
```

Once the environment has been created and all required packages have been installed, activate it with:

```bash
conda activate DenoisingRotationEnv_Test
```

## 2. Dataset preparation

These experiments assume that the data have already been converted into `.h5` format.

As a first step, download the datasets from the following sources:

- **PAMAP2**: https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring
- **MHEALTH**: https://archive.ics.uci.edu/dataset/319/mhealth+dataset
- **REALDISP**: https://archive.ics.uci.edu/dataset/305/realdisp+activity+recognition+dataset
- **WEAR**: https://www.kaggle.com/competitions/2nd-wear-dataset-challenge/data

Once the datasets have been downloaded, create a `datasets` folder in the main project directory. Then, place the files under `./datasets`. After decompressing the archives, move all files corresponding to each participant into the `normal` subdirectory, following the structure below:

```text
datasets
├── MHEALTH
│   └── normal
│       ├── File 1
│       ├── File 2
│       └── ...
├── PAMAP2
│   └── normal
│       ├── File 1
│       ├── File 2
│       └── ...
└── REALDISP
    └── normal
        ├── File 1
        ├── File 2
        └── ...
```

In the case of **MHEALTH**, please follow the naming pattern `mHealth_subject{id_of_subject}`.

In the case of **REALDISP**, the files should follow the naming pattern `subject{id}_{ideal|self}.log`.

In the case of **PAMAP2**, only the activities from the protocol are used, corresponding to the 12 activities considered in this work. The naming pattern for the files is `subject10{id_of_subject}.dat`.

The only dataset with a slightly different structure is **WEAR**. In this case, all files from the different participants should be placed under:

```text
./datasets/WEAR/kaggle/input/2nd-wear-dataset-challenge/train/
```

Once the datasets are correctly placed and processed, the experiments can be run normally.

## 3. Running the experiments

Inside the folder `Experiment10/jobs`, you can find two subdirectories. One is for pretraining:

```text
Experiment10/jobs/pretrain
```

and the other is for fine-tuning in the Human Activity Recognition task:

```text
Experiment10/jobs/finetuning
```

You must run the pretraining stage first in order to obtain the weights. After that, you can run the fine-tuning stage.

The following command runs the pretraining stage:

```bash
python Experiment10/src/siamese4.py --batch_size 512 --data_path ./ --deterministic --device cuda:0 --early_stopping 30 --epochs 200 --learning_rate 0.0005 --max_angle_deg 30.0 --num_workers 4 --output_path Experiment10/results --weight_decay 1e-05 --body_position right_wrist --cv_fold 0 --dataset_name MHEALTH --max_angle_augmentation 180.0 --probability 1.0 --rotation_view 4 --seed 42
```

The following command runs the fine-tuning stage:

```bash
python Experiment10/src/finetuning.py --batch_size 512 --data_path ./ --deterministic --device cuda:0 --early_stopping 30 --epochs 200 --learning_rate 0.0005 --max_angle_deg 30.0 --num_workers 4 --output_path Experiment10/results --weight_decay 1e-05 --body_position right_wrist --body_position_1 right_wrist --cv_fold 0 --dataset_name MHEALTH --max_angle_augmentation 180.0 --probability 1.0 --rotation_view 4 --samples_per_class 1000000 --seed 42
```

These commands run the pretraining and fine-tuning stages for the **right wrist** position in **MHEALTH**, using **fold number 0** and **seed 42**.

## 4. Output structure

This execution produces the following results structure:

```text
Experiment10/results/results/dataset_MHEALTH
└── position_right_wrist
    └── fold_0
        └── SiamSiamMAEGramm
            └── seed_42
                └── prob_1.0_maxangle_180.0_tao_100_view_4
                    ├── best_model_classifier.pth
                    ├── best_model_full.pth
                    ├── dataset_config.json
                    ├── experiments_config.json
                    ├── LowDataRegimes
                    │   └── samples_per_class_1000000
                    │       └── from _right_wrist_to_right_wrist
                    │           ├── best_model_classifier_Linear_backbonefreeze_False.pth
                    │           ├── best_model_classifier_Linear_backbonefreeze_True.pth
                    │           ├── best_model_classifier_MLP_backbonefreeze_False.pth
                    │           ├── best_model_classifier_MLP_backbonefreeze_True.pth
                    │           ├── dataset_config.json
                    │           ├── experiments_config.json
                    │           ├── tensorboard
                    │           │   ├── events.out.tfevents.1772982738.focs.1407348.0
                    │           │   ├── events.out.tfevents.1772982775.focs.1407348.1
                    │           │   ├── events.out.tfevents.1772982790.focs.1407348.2
                    │           │   ├── events.out.tfevents.1772982805.focs.1407348.3
                    │           │   ├── events.out.tfevents.1772989005.focs.1592756.0
                    │           │   ├── events.out.tfevents.1772989043.focs.1592756.1
                    │           │   ├── events.out.tfevents.1772989058.focs.1592756.2
                    │           │   └── events.out.tfevents.1772989073.focs.1592756.3
                    │           ├── test_metrics_classifier_Linear_backbonefreeze_False.json
                    │           ├── test_metrics_classifier_Linear_backbonefreeze_True.json
                    │           ├── test_metrics_classifier_MLP_backbonefreeze_False.json
                    │           ├── test_metrics_classifier_MLP_backbonefreeze_True.json
                    │           ├── training_config.json
                    │           ├── training_history_classifier_Linear_backbonefreeze_False.json
                    │           ├── training_history_classifier_Linear_backbonefreeze_True.json
                    │           ├── training_history_classifier_MLP_backbonefreeze_False.json
                    │           ├── training_history_classifier_MLP_backbonefreeze_True.json
                    │           ├── training_summary_classifier_Linear_backbonefreeze_False.json
                    │           ├── training_summary_classifier_Linear_backbonefreeze_True.json
                    │           ├── training_summary_classifier_MLP_backbonefreeze_False.json
                    │           └── training_summary_classifier_MLP_backbonefreeze_True.json
                    ├── parameter_counts.json
                    ├── tensorboard
                    │   ├── events.out.tfevents.1772982124.focs.1313361.0
                    │   ├── events.out.tfevents.1772982191.focs.1319402.0
                    │   ├── events.out.tfevents.1772982682.focs.1319402.1
                    │   ├── events.out.tfevents.1772983411.focs.1493827.0
                    │   ├── events.out.tfevents.1772983444.focs.1495241.0
                    │   ├── events.out.tfevents.1772987897.focs.1497126.0
                    │   ├── events.out.tfevents.1772988459.focs.1504199.0
                    │   └── events.out.tfevents.1772988957.focs.1504199.1
                    ├── test_metrics_classifier.json
                    ├── training_config.json
                    ├── training_history_classifier.json
                    ├── training_history.json
                    ├── training_summary_classifier.json
                    └── training_summary.json
```


## 5. Other body positions

If you want to run the experiments for other body positions, you can replace `right_wrist` with any of the following:

- `left_wrist`
- `right_ankle`
- `left_ankle`
