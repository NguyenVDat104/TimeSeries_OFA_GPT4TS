# OFA - One Fits All cho Time Series Forecasting

Thu muc nay chua phan thuc nghiem **One Fits All (OFA)** trong repo
`LLMsForTimeSeries-main`. Code duoc dung de huan luyen va danh gia cac mo
hinh du bao chuoi thoi gian, gom:

- `GPT4TS`: mo hinh chinh dua tren pretrained language model.
- `DLinear`, `NLinear`, `DLinear_plus`: cac baseline/ablation don gian hon.
- `PatchTST`: baseline theo patching cho time series.

README nay tap trung vao cach chay code trong thu muc `OFA`.

## Cau truc thu muc

```text
OFA/
+-- data_provider/      # Dataset loader va DataLoader factory
+-- models/             # Dinh nghia cac mo hinh GPT4TS, PatchTST, DLinear...
+-- script/             # Shell scripts chay thi nghiem
+-- utils/              # Metric, early stopping, learning-rate schedule...
+-- embed.py
+-- main.py             # Entry point huan luyen/danh gia
+-- README.md
```

## Moi truong

Khuyen nghi dung Python 3.8+ va PyTorch co CUDA neu muon huan luyen tren GPU.

Cac thu vien chinh ma code dang su dung:

```bash
pip install numpy pandas scikit-learn statsmodels matplotlib tqdm torch transformers
```

Neu may khong co GPU, can dieu chinh code/tham so device truoc khi chay vi
`main.py` mac dinh dung CUDA theo `--gpu_loc`.

## Chuan bi du lieu

Dat du lieu trong thu muc:

```text
OFA/datasets/
```

Vi du voi bo ETT:

```text
OFA/datasets/ETT-small/ETTh1.csv
OFA/datasets/ETT-small/ETTh2.csv
OFA/datasets/ETT-small/ETTm1.csv
OFA/datasets/ETT-small/ETTm2.csv
```

Voi du lieu custom, file CSV can co cot `date`, cac cot feature, va cot target
o cuoi hoac duoc chi dinh bang `--target`.

Vi du:

```csv
date,feature_1,feature_2,OT
2021-01-01 00:00:00,0.12,3.4,10.5
2021-01-01 01:00:00,0.18,3.1,10.9
```

Loader `Dataset_Custom_BS` chia du lieu theo ti le:

- train: 70%
- validation: 10%
- test: 20%

## Chay nhanh

Di chuyen vao thu muc OFA:

```bash
cd "C:/Times Series/LLMsForTimeSeries-main/OFA"
```

Chay ablation OFA tren ETTh1/ETTh2:

```bash
bash ./script/ETTh_GPT2.sh
```

Chay ablation OFA tren ETTm1/ETTm2:

```bash
bash ./script/ETTm_GPT2.sh
```

Chay cac bo du lieu khac:

```bash
bash ./script/weather.sh
bash ./script/electricity.sh
bash ./script/traffic.sh
bash ./script/illness.sh
```

Neu muon chay cac baseline don gian hon:

```bash
bash ./script/simple/ETTh_simple.sh
bash ./script/simple/ETTm_simple.sh
```

## Chay mot lenh rieng le

Vi du huan luyen `GPT4TS` tren `ETTh1` voi horizon 96:

```bash
python main.py \
  --root_path ./datasets/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_336_96_ori_ofa \
  --data ett_h \
  --seq_len 336 \
  --label_len 0 \
  --pred_len 96 \
  --batch_size 256 \
  --learning_rate 0.0001 \
  --train_epochs 10 \
  --d_model 768 \
  --n_heads 4 \
  --d_ff 768 \
  --dropout 0.3 \
  --enc_in 7 \
  --c_out 7 \
  --freq 0 \
  --patch_size 16 \
  --stride 8 \
  --percent 100 \
  --gpt_layers 6 \
  --model GPT4TS \
  --gpu_loc 0 \
  --cos 1 \
  --tmax 20 \
  --is_gpt 1 \
  --itr 3 \
  --save_file_name ETTh_result.txt
```

Ket qua se in ra `mse_mean`, `mse_std`, `mae_mean`, `mae_std` sau khi chay
xong cac lan lap `--itr`.

## Chay voi du lieu custom

File `script/train_two_custom_datasets.sh` la mau cho hai dataset tuy chinh.
Can sua cac bien dau file:

```bash
DATA_NAMES=("dataset1" "dataset2")
ROOT_PATHS=("./datasets/dataset1/" "./datasets/dataset2/")
DATA_PATHS=("dataset1.csv" "dataset2.csv")
TARGETS=("OT" "OT")
```

Sau do chay:

```bash
bash ./script/train_two_custom_datasets.sh
```

Script nay tu suy ra so kenh dau vao tu header CSV va gan vao `--enc_in` /
`--c_out`.

## Tham so quan trong

| Tham so | Y nghia |
| --- | --- |
| `--root_path` | Thu muc chua file du lieu |
| `--data_path` | Ten file du lieu |
| `--data` | Kieu dataset: `ett_h`, `ett_m`, `custom`, `tsf_data` |
| `--features` | `M` cho multivariate, `S` cho single target |
| `--target` | Ten cot target khi dung `features=S` hoac custom CSV |
| `--seq_len` | Do dai chuoi dau vao |
| `--pred_len` | Do dai horizon can du bao |
| `--label_len` | Do dai label context; cac script OFA thuong de `0` |
| `--enc_in` | So kenh dau vao |
| `--c_out` | So kenh dau ra |
| `--model` | `GPT4TS`, `PatchTST`, `DLinear`, `NLinear`, `DLinear_plus` |
| `--model_id` | Ten thi nghiem; anh huong checkpoint va mot so nhanh logic |
| `--percent` | Phan tram train set duoc dung |
| `--itr` | So lan lap thi nghiem |
| `--gpu_loc` | ID GPU trong CUDA visible devices |
| `--save_file_name` | File log tong hop ket qua |

Luu y: trong code, neu `model_id` co chuoi `ofa`, loader va loss se di theo
nhanh logic OFA.

## Checkpoint va log

Moi lan lap luu checkpoint tai:

```text
OFA/checkpoints/<model_id>_<itr_index>/checkpoint.pth
```

Neu checkpoint da ton tai, `main.py` se bo qua lan lap tuong ung va in:

```text
<model_id> has done!!
```

Ket qua tong hop duoc ghi vao file duoc truyen qua `--save_file_name`, vi du:

```text
ETTh_result.txt
```

## Trich dan

Neu su dung code OFA goc, vui long trich dan:

```bibtex
@inproceedings{zhou2023onefitsall,
  title={{One Fits All}: Power General Time Series Analysis by Pretrained LM},
  author={Tian Zhou, Peisong Niu, Xue Wang, Liang Sun, Rong Jin},
  booktitle={NeurIPS},
  year={2023}
}
```

Neu su dung repo `LLMsForTimeSeries-main` cho cac thuc nghiem ablation, tham
khao them citation cua repo goc o README cap tren.
