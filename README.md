# OLHWG-PageSynth

## 1. 项目简介

本项目是 ICLR 2025 论文 **《Decoupling Layout from Glyph in Online Chinese Handwriting Generation》** 的复现与工程化实现，基于 **CASIA-OLHWDB 在线手写数据集（1020 位书写者）**。

论文将整行中文手写生成拆成两层：

1. **布局生成器**：使用 LSTM 预测每个字符的边界框；
2. **字符合成器**：使用 1D U-Net + DDPM 在字符框内生成对应风格的轨迹。

本项目完成了：

1. **布局/单字复现**：完成单字生成、官方行级生成和页级拼装；论文评测用的文本行识别器未公开，因此 AR/CR 无法复现。
2. **数据**：`datas_full.npy` 的 1020 位作者 key 完整，提供 set1/set2/set3 三种选择；当前使用 set3（206 官方 + 814 重建）。具体内容见「4.1 `datas_full.npy` 的三种选择」。
3. **页面级风格**：从 `.wptt` 提取行距、行首缩进、行倾斜等页面级排版统计。
4. **批量**：支持页级批量生成，按实际可用页处理，支持断点恢复与 `batch_status.json`。

## 2. 项目结构

```text
OLHWG-PageSynth/
├── configs/
│   ├── default.yaml                        # 模型、数据与输出路径配置
│   └── author_split.yaml                   # 作者训练/测试页划分（派生配置）
├── docs/
│   └── data_missing.md                     # 数据缺失原因与可恢复性
├── data/
│   ├── metadata.csv
│   ├── raw/                                # 原始 .pot/.wptt 目录
│   └── processed/
│       ├── datas.npy                       # 官方单字数据（1020 位作者）
│       ├── datas_full.npy                  # 当前选源单字数据（206 官方 + 814 重建）
│       ├── datas_set1/2/3*.npy             # 三种数据组合
│       ├── datas_rebuilt_300.npy           # 300 位不完整作者重建子集
│       ├── test_datas.npy                  # 单字测试集
│       ├── writer_id_map.json              # 连续索引与原编号映射
│       ├── all_datas.npy                   # 行级数据集（1219 页，不是全量）
│       ├── writer_completeness.csv         # 每位作者的官方/重建字数与选源
│       ├── writer_sources_3sets.csv        # 三种选择的逐作者来源
│       ├── data_audit.md                   # 数据完整度与来源核对
│       ├── dictionary.npy                  # 行字典（3057 类）
│       ├── mydict.npy                      # 单字字典（4055 类）
│       ├── char_boxes.npy                  # 字符边界框先验
│       ├── char_lengths.npy                # 字符平均长度
│       ├── page_stats.npy                  # 页面级排版统计
│       ├── backups/                        # 历史数据/风格缓存备份
│       └── style_features/
│           └── *.pt                        # 当前选源对应的风格特征缓存
├── checkpoints/
│   ├── pretrained/
│   │   ├── unetddpm450000.pth              # DDPM 去噪网络权重
│   │   ├── style_encoder450000.pth         # 风格编码器权重
│   │   └── boxlstm3000.pth                 # 行布局 LSTM 权重
│   └── finetuned/
├── src/
│   ├── models/
│   │   ├── __init__.py
│   │   ├── basemodel.py                    # 1D U-Net 基础模块
│   │   ├── unet_ddpm.py                    # DDPM 训练/采样
│   │   ├── style_encoder.py                # 多尺度风格编码器
│   │   └── box_lstm.py                     # 行布局 LSTM
│   ├── datasets/
│   │   ├── __init__.py
│   │   ├── char_dataset.py                 # 单字数据集
│   │   ├── load_pot.py                     # .pot 解析
│   │   ├── load_wptt.py                    # .wptt 解析
│   │   └── page_dataset.py                 # 行级数据与字符框提取
│   ├── pipeline/
│   │   ├── __init__.py
│   │   ├── box_layout.py                   # 条件/无条件布局
│   │   ├── task_store.py                   # 旧任务状态库（未使用）
│   │   ├── page_generator.py               # 旧整页库（未使用）
│   │   ├── line_assembler.py               # 单行/单字轨迹拼装
│   │   └── style_extractor.py              # 风格特征提取
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── char_metrics.py                 # 单字内容/风格/DTW 指标
│   │   ├── dtw_metric.py                   # 归一化 DTW
│   │   └── layout_metrics.py               # ∇1–∇8 布局指标
│   └── utils/
│       ├── __init__.py
│       ├── data_utils.py                   # 轨迹清洗、归一化
│       ├── draw_utils.py                   # 轨迹/页面绘制
│       └── logger.py                       # 日志配置
├── scripts/
│   ├── data/
│   │   ├── rebuild_datas.py                # 从 .pot 重建单字数据
│   │   ├── make_data_sets.py               # 生成 set1/set2/set3
│   │   ├── select_data_choice.py           # 切换 set1/set2/set3
│   │   ├── build_char_boxes.py             # 统计字符框先验
│   │   ├── build_char_lengths.py           # 统计字符平均长度
│   │   ├── build_page_stats.py             # 提取页面排版统计
│   │   └── prepare_data.py                 # 缓存作者风格特征
│   ├── train/
│   │   └── train_layout.py                 # 训练行布局 LSTM
│   ├── inference/
│   │   ├── infer_char_spec.py              # 单字入口（读作者 npy）
│   │   ├── infer_line_official.py          # 官方行级（all_datas）
│   │   ├── infer_line_spec.py              # 自定义文本行级
│   │   ├── infer_writer_pages.py           # 页级逐行生成/批量
│   │   ├── export_page_bundle.py           # 页级中间格式导出
│   │   └── write_wptt.py                   # 生成 .wptt
│   ├── powershell/
│   │   ├── infer-single-page.ps1           # 指定 WPTT 单页生成
│   │   ├── infer-single-line-official.ps1  # 官方 all_datas 单行生成
│   │   └── infer-batch-pages.ps1           # 按书写者批量页级生成
│   └── evaluation/
│       ├── evaluate_spec_page.py           # 页级结构验收
│       ├── evaluate_layout.py              # 布局指标评测
│       └── compare_single_char.py          # 官方式单字对比
├── outputs/
│   ├── eval_layout_retest.json             # 当前布局指标结果
│   └── experiments/_spec_test/             # 小样本验收结果
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## 3. 环境配置

```bash
pip install -r requirements.txt
```

PyTorch 可按本机 CUDA 版本安装：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

## 4. 数据集

使用 CASIA-OLHWDB 的两个子集，二者由同一批 1020 位书写者产生：

| 用途 | 数据集 | 原始格式 | 本项目使用 |
|---|---|---|---|
| 单字风格 | CASIA-OLHWDB 1.0–1.2 | `.pot` | `datas_full.npy` |
| 页面级排版 | CASIA-OLHWDB 2.0–2.2 | `.wptt` | `page_stats.npy` |
| 行布局 | CASIA-OLHWDB 2.0–2.2 | `.npy` | `all_datas.npy` |

下载地址、目录放置方式和预处理命令统一放在「5 数据准备」。

### 4.1 `datas_full.npy` 的三种选择

HuggingFace 官方发布的 `datas.npy` 包含 1020 位作者，但其中 300 位仅有 194–269 字；这是官方发布数据本身的不完整，不是本项目造成的。`.pot` 可以重建出更多字，但重建轨迹与官方 `datas.npy` 不完全一致，因此保留三种明确的数据组合。

不一致的原因：

1. `.pot` 的原始采样点密度与官方预处理后的 `datas.npy` 不同；同一字符在 `.pot` 中为 23 个点，而 `datas.npy` 中为 58 个点，说明官方还做了重采样或清洗。
2. 官方仓库没有提供完整的数据预处理代码；README 也说明部分文件未保留，无法复现全部预处理参数。
3. 本项目的 `.pot` 重建使用独立归一化流程，与官方预处理不能逐点对齐。

| 选择 | 文件 | 组合 | 说明 |
|---|---|---|---|
| set1 | `datas_set1_official.npy` | 1020 官方 | 不补重建；300 位不完整作者仍是 194–269 字 |
| set2 | `datas_set2_official_300rebuilt.npy` | 720 官方 + 300 重建 | 只补 300 位不完整作者 |
| set3 | `datas_set3_official_814rebuilt.npy` | 206 官方 + 814 重建 | 继续把 514 位“重建字数 > 官方字数”的完整作者替换为重建 |

`datas_full.npy` 是**本地运行副本**，不随仓库上传。用户在本地生成 set3 后，将它作为当前运行数据；`style_features/` 也按 set3 在本地重算。

这三份 `.npy` **不在本仓库提供下载**。它们需要用户本地从官方数据生成：

- 原始 CASIA 数据与 HuggingFace 预处理数据：见「5 数据准备」。

本仓库不作为数据下载源；仓库只提供重建与选择脚本。

### 4.2 三种选择的构造方式

```text
set1: 每个作者都用 datas.npy
set2: 如果作者官方字数 < 1000，则用重建；否则用官方
set3: 如果作者官方字数 < 1000 或 重建字数 > 官方字数，则用重建；否则用官方
```

逐作者来源、官方字数、重建字数、最终选择：

- `data/processed/writer_completeness.csv`
- `data/processed/writer_sources_3sets.csv`
- `data/processed/datas_rebuilt_300.npy`：300 位不完整作者的重建子集

### 4.3 从 `.pot` 重建

重建入口：

```powershell
python scripts/data/rebuild_datas.py `
  --output data/processed/datas_rebuilt_all.npy
```

它从 `data/raw/Pot1.0*/Pot1.1*/Pot1.2*` 生成全量重建结果，默认写入 `datas_rebuilt_all.npy`，不会覆盖当前 `datas_full.npy`。  
如输出文件已存在，脚本默认拒绝覆盖；确需覆盖时显式添加 `--overwrite`。

随后按 set1/set2/set3 规则生成所需数据组合；`--sets` 可只生成其中一部分：

```powershell
# 生成全部三套
python scripts/data/make_data_sets.py `
  --rebuilt data/processed/datas_rebuilt_all.npy `
  --sets set1 set2 set3

# 只生成 set2
python scripts/data/make_data_sets.py `
  --rebuilt data/processed/datas_rebuilt_all.npy `
  --sets set2
```

当前 `.pot` 重建流程与官方 `datas.npy` 不一致，原因是 `.pot` 原始点密度不同、官方完整预处理代码未公开、本项目采用独立归一化；因此重建结果**不能视为官方数据**，这正是需要三种选择、而不是直接覆盖官方数据的原因。

重建后必须重算风格缓存：

```powershell
python scripts/data/prepare_data.py --num_samples 1
```

本地生成的数据文件：

```text
data/processed/datas_set1_official.npy
data/processed/datas_set2_official_300rebuilt.npy
data/processed/datas_set3_official_814rebuilt.npy
```

逐作者来源记录：

```text
data/processed/writer_sources_3sets.csv
data/processed/writer_completeness.csv
```

### 4.4 切换方式

```powershell
# 例：切到 set2；先 dry-run 确认
python scripts/data/select_data_choice.py --choice set2 --dry-run

# 实际切换，并清空旧风格缓存（之后重算）
python scripts/data/select_data_choice.py --choice set2 --rebuild-style
python scripts/data/prepare_data.py --num_samples 1
```

不应仅替换 `datas_full.npy` 而沿用旧 `style_features/`，否则风格缓存和单字数据不对应。

`all_datas.npy` 当前只有 **1219 个文本页 / 63,653 行**，而 `author_split.yaml` 有 **5,092 页**；缺少官方行参考的页按“禁止生成”处理。单字完整度与三套数据记录见：

- `data/processed/writer_completeness.csv`
- `data/processed/writer_sources_3sets.csv`
- `data/processed/data_audit.md`

数据集版权归中国科学院自动化研究所（NLPR）所有，请仅用于学术研究。

## 5. 数据准备

### 5.1 CASIA 原始数据

官方数据库入口：

<http://www.nlpr.ia.ac.cn/databases/handwriting/Home.html>

数据仅用于学术研究，需按官网申请流程获取。下载后按以下目录放置原始 `.pot` / `.wptt`：

```text
data/raw/
├── Pot1.0Train/, Pot1.0Test_2/
├── Pot1.1Train_2/, Pot1.1Test_2/
├── Pot1.2Train_2/, Pot1.2Test/
├── WPTT2.0-Train/, WPTT2.0-Test/
├── WPTT2.1-Train/, WPTT2.1-Test/
└── WPTT2.2-Train/, WPTT2.2-Test/
```

用途：

- `.pot`：每位书写者的单字样本，用于构造 `datas.npy` / `datas_full.npy` 和单字风格参考；
- `.wptt`：文本页文件，用于页面文本、换行、缩进、行距和页级生成；
- 目录名是官方 DB1.0–1.2 / DB2.0–2.2 的划分，下载后保持原目录名，代码按这些路径读取。

### 5.2 HuggingFace 预处理数据与权重

HuggingFace 数据集页面：

<https://huggingface.co/datasets/Immortalman12/OLHWD/tree/main>

获取方式可任选其一：从该页面手动下载并放入指定目录，或运行下文的下载命令。

推理需要以下三个预训练权重：

- `unetddpm450000.pth`：DDPM 去噪网络，生成单字轨迹；
- `style_encoder450000.pth`：多尺度风格编码器，从参考单字提取风格特征；
- `boxlstm3000.pth`：行布局 LSTM，预测字符边界框。

执行以下命令创建目录并下载：

```bash
mkdir -p checkpoints/pretrained
wget -P checkpoints/pretrained \
  https://huggingface.co/datasets/Immortalman12/OLHWD/resolve/main/unetddpm450000.pth
wget -P checkpoints/pretrained \
  https://huggingface.co/datasets/Immortalman12/OLHWD/resolve/main/style_encoder450000.pth
wget -P checkpoints/pretrained \
  https://raw.githubusercontent.com/singularityrms/OLHWG/main/bonibox_gen/boxlstm3000.pth
```

辅助 `.npy` 文件用于单字、行级布局和评测：

- `datas.npy`：1020 位作者的官方单字数据；
- `all_datas.npy`：行级页面数据，提供文本、真实框和行轨迹；
- `dictionary.npy`：行级字符字典，供 `BoxLstm` 查询字符先验；
- `mydict.npy`：单字字典，供 DDPM 字符标签和输出映射使用；
- `test_datas.npy`：单字测试集，供单字评测使用。

执行以下命令创建目录并下载：

```bash
mkdir -p data/processed
wget -P data/processed \
  https://huggingface.co/datasets/Immortalman12/OLHWD/resolve/main/datas.npy
wget -P data/processed \
  https://huggingface.co/datasets/Immortalman12/OLHWD/resolve/main/all_datas.npy
wget -P data/processed \
  https://huggingface.co/datasets/Immortalman12/OLHWD/resolve/main/dictionary.npy
wget -P data/processed \
  https://huggingface.co/datasets/Immortalman12/OLHWD/resolve/main/mydict.npy
wget -P data/processed \
  https://huggingface.co/datasets/Immortalman12/OLHWD/resolve/main/test_datas.npy
```

命令说明：

- `mkdir -p`：创建目标目录；目录已存在时不报错；
- `wget -P`：将文件下载到指定目录；
- 这两组命令只下载文件，不执行数据预处理。

### 5.3 其他预处理

数据下载完成后，需要构建以下行布局先验：

- `build_char_boxes.py`：按字符类别统计行内边界框先验，供 `BoxLstm` 使用；
- `build_char_lengths.py`：统计每个字的平均轨迹长度；
- `build_page_stats.py`：从 `.wptt` 统计行距、缩进和倾斜等页面级参数。

执行：

```bash
python scripts/data/build_char_boxes.py
python scripts/data/build_char_lengths.py
python scripts/data/build_page_stats.py
```

`datas_full.npy` 的生成见「4.3 从 `.pot` 重建」，选择与切换见「4.4 切换方式」。

## 6. 规格化生成入口

### 6.1 单字

```bash
python scripts/inference/infer_char_spec.py \
  --char 美 --author_id 10 --seed 7
```

- 直接从作者单字 npy（`datas_full.npy`）取 15 个真实单字构造风格参考，等价官方 `get_style_batch_10`；
- 目标字长度取该字真实样本长度；
- 输出 `char.npy`、`char.png`、`meta.json`。

### 6.2 行级（官方）

```powershell
.\scripts\powershell\infer-single-line-official.ps1 `
  -WriterIndex 138 -Line 11 -PrefixLen 0
```

- 目标行、真实框、行风格全部来自 `all_datas.npy`；
- 对应官方 `generate_line.py` 的 `get_line/get_style_ref`；
- `-PrefixLen` 支持 `0/10/all`；
- 输出 `line.npy + line.png + meta.json`。

### 6.3 行级（自定义文本，非官方）

```bash
python scripts/inference/infer_line_spec.py \
  --text 美国国家 --author_id 10 --prefix_len 0
```

- `--prefix_npz`：直接提供 `boxes`（`[h,w,center,delta]`）和 `chars`；
- 或 `--reference_page/--reference_line` 从 `all_datas` 参考行取前缀；
- `--prefix_len` 支持 `0`、整数、`all`；
- 输出 `line.npy`、`line.png`、`meta.json`（含前缀字符和框）。

### 6.4 页级单页

```powershell
.\scripts\powershell\infer-single-page.ps1 `
  -Wptt "data/raw/WPTT2.0-Train/011-P18.wptt" `
  -AuthorId 10 `
  -PrefixLen 0 `
  -MaxLines 0 `
  -OutDir "outputs/single_page"
```

- `-Wptt`：指定单个 `.wptt` 页面；
- `-AuthorId`：连续索引，必须与 WPTT 文件名的原编号一致；
- `-PrefixLen`：`0`、整数或 `all`；
- `-MaxLines 0`：生成整页全部行；设为 `1` 可只生成首行；
- 输出目录：`OutDir/author_XXXX/page_00/`，包含 `page.npy`、`page.png`、`page.json`；
- 具体生成流程见「7 页级实现方式」。

### 6.5 页级批量

```bash
python scripts/inference/infer_writer_pages.py \
  --author_ids 10 --max_pages 5 --prefix_len 0
```

- `--author_ids`：按连续索引生成；页列表来自 `configs/author_split.yaml` 的实际可用页；
- `--max_pages`：每位作者最多生成页数；
- `--prefix_len`：`0`、整数或 `all`；
- 输出 `page.npy`、`page.png`、`page.json`，并写 `batch_status.json`；
- 已完成且可解析的页自动跳过，支持中断恢复；
- 无官方参考页时默认阻断，详见「10 已知限制」；
- 无参考倾斜、缩进扰动、行距扰动参数见「7 页级实现方式」；
- 具体页面解析、参考匹配、布局与字形生成、页级组装流程见「7 页级实现方式」。

### 6.6 WPTT 写出

```bash
python scripts/inference/export_page_bundle.py \
  --page_dir outputs/single_page/author_0010/page_00

python scripts/inference/write_wptt.py \
  --page_dir outputs/single_page/author_0010/page_00 \
  --out outputs/single_page/author_0010/page_00/generated.wptt
```

- 写出器按 `load_wptt` 的文件顺序生成二进制 `.wptt`；
- 已验证 author 10 整页可被 `load_wptt` 读回：1226 条笔画、9 行；
- 发布版 WPTT 格式本身没有字符级 `stroke_indices`，字符级信息保留在 `page_bundle.json`；生成 WPTT 只有行级 `stroke_indices` 和字符标签。

## 7. 页级实现方式

页级入口由 `infer_writer_pages.py` 实现，单页入口与其共用同一套生成逻辑。流程如下：

1. **页面解析**：读取目标 `.wptt` 的行记录，取得每行文本、字符数和行内笔画索引；保持原始换行结构。
2. **参考页定位**：按整页行文本在 `all_datas.npy` 中匹配对应官方页面。匹配成功时读取该页的真实行框和字符序列；匹配失败时按页级阻断策略停止该页生成。
3. **行级参考**：为每行准备 `prefix_boxes` 与 `prefix_chars`。前 P 个时间步使用参考行字符类别，生成段切换为目标行字符类别；P 由 `--prefix_len` 控制，支持 `0`、整数和 `all`。
4. **布局预测**：`BoxLstm` 输出每字的 `[h, w, center, delta]`，再转换为 `[ymax, ymin, xmax, xmin]`。有 prefix 时，前 P 个框使用参考值，后续框由 LSTM 生成。
5. **单字生成**：按目标字符逐字调用 DDPM，使用作者单字 npy 中该字的真实长度和风格特征；每个字生成后强制末点 `state=-1`，避免相邻字连线。
6. **页级组装**：
   - 缩进：按 WPTT 行首 `x_min` 计算基础缩进，再叠加 `--indent_jitter` 控制的有界均匀扰动，结果不小于 0；
   - 行距：以 `page_stats.npy` 的均值和标准差为基准，施加 `--y_jitter_ratio` 控制的相对扰动，并裁剪到基准值的上下界；
   - 倾斜：有参考前缀时强制不倾斜；无参考时由 `--tilt_mode` 决定：`none` 不倾斜，`page_stats` 使用页面统计斜率，`fixed` 使用 `--tilt_value`；`--tilt_scale` 控制统计斜率缩放，`--tilt_max` 限制斜率绝对值。
7. **结果保存**：输出 `page.npy`、`page.png`、`page.json`。`page.json` 记录每行文本、缩进、行距、`point_start/point_end`、字符框和字符点区间，供后续导出 `page_bundle.json` 与 `.wptt`。
8. **批量控制**：按 `author_split.yaml` 的实际可用页遍历；已完成且可解析的页跳过；`batch_status.json` 记录 `done/skipped/failed/blocked_no_reference`。

组装参数示例：

```powershell
python scripts/inference/infer_writer_pages.py `
  --author_ids 10 --prefix_len 0 `
  --tilt_mode page_stats --tilt_scale 1.0 --tilt_max 0.08 `
  --indent_jitter 0.02 --y_jitter_ratio 0.08
```

默认值：

- `--tilt_mode page_stats`：无参考时使用页面统计斜率；有参考时仍不倾斜；
- `--tilt_scale 1.0`：`page_stats` 模式的统计斜率缩放；
- `--tilt_value 0.0`：`fixed` 模式使用的倾斜斜率；
- `--tilt_max 0.08`：无参考斜率绝对值上限；
- `--indent_jitter 0.02`：缩进最大绝对扰动；
- `--y_jitter_ratio 0.08`：行距最大相对扰动，设为 `0` 可关闭行距扰动。

## 8. 布局指标评测

```bash
python scripts/evaluation/evaluate_layout.py     --config configs/default.yaml     --n_writers 200 --lines_per_writer 3 --prefix_len 10     --output outputs/eval_layout_retest.json
```

∇1–∇8 为论文 Table 2 定义的相邻字符二值几何特征差异，数值越低表示生成布局与真实布局越接近：

| 指标 | 含义 |
|---|---|
| ∇1 | 相邻字符几何中心的平均垂直距离 |
| ∇2 | 相邻字符几何中心的平均水平距离 |
| ∇3 | 相邻字符上边界的平均距离 |
| ∇4 | 相邻字符下边界的平均距离 |
| ∇5 | 相邻字符左边界的平均距离 |
| ∇6 | 相邻字符右边界的平均距离 |
| ∇7 | 相邻字符边界框高度的平均比值 |
| ∇8 | 相邻字符边界框宽度的平均比值 |

当前实测：

- 代理测试集：`all_datas` 最后 200 页，每页 3 行；
- 有效行数：**516**；
- 结果文件：`outputs/eval_layout_retest.json`；
- 指标：∇1–∇8。

| 指标 | 无 prefix | 同线 10 字 prefix（teacher forcing 诊断） | 论文 In-Context（参考） |
|---|---:|---:|---:|
| ∇1 | 0.0442 | 0.0430 | 0.046 |
| ∇2 | 0.1247 | 0.0846 | 0.122 |
| ∇3 | 0.0576 | 0.0560 | 0.062 |
| ∇4 | 0.0599 | 0.0569 | 0.058 |
| ∇5 | 0.1309 | 0.0926 | 0.129 |
| ∇6 | 0.1336 | 0.0970 | 0.129 |
| ∇7 | 0.3813 | 0.3780 | 0.364 |
| ∇8 | 0.4031 | 0.3910 | 0.419 |

解释：

- `unconditional`：整行由 `BoxLstm` 预测；
- `conditional_prefix`：同一测试行的前 10 个真实框作为 prefix，只评估后段；
- 这是**同线 teacher forcing 诊断**，不是按作者/参考页匹配的论文 In-Context；
- 因此 `conditional_prefix` 的数值不能作为论文 In-Context 结果；
- AR/CR 无法计算：官方文本行识别器未发布。

代理划分和论文 Table 3 的差异：

- `all_datas` 没有官方行级 train/test 划分；
- 当前取最后 200 页作为代理测试集，不是论文的 200 位作者；
- 该结果只用于检查布局模型是否正常，不作为论文指标的严格复现。

## 9. 实现记录

### 9.1 `char_len` 使用全局中位数导致复杂字结构错误

- **现象**：简单字清晰，复杂字轨迹异常。
- **原因**：训练时每个字 label 长度是该字的真实长度（14–104 步），推理时统一使用全局中位数 57 步。
- **处理**：从 `datas_full.npy` 查询每个字的真实长度。

### 9.2 `num_samples=3` 模糊风格特征

- **现象**：缓存 `.pt` 后生成质量低于现场提取。
- **原因**：官方 `get_style_batch_10` 仅采样 1 次，多次平均会模糊风格特征。
- **处理**：改为 `num_samples=1`。

### 9.3 `L` 动态化导致位置编码异常

- **现象**：将 `L` 从 120 改小到 72 或 104 后整页生成失败。
- **原因**：模型训练时的时间步长在 100–120 附近，动态改小后位置编码落在分布外。
- **处理**：`L` 固定为 120。

### 9.4 原始 `datas.npy` 中 300 位作者数据不完整

- **现象**：`datas.npy` 有 1020 个 slot，其中 300 个只有约 260 字。
- **原因**：HuggingFace 官方发布版本中 DB1.2 的 300 位作者数据不完整；这是发布数据本身的问题，不是本项目造成的。
- **处理**：从 `.pot` 重建完整的 `datas_full.npy`，并生成 `writer_id_map.json`。

### 9.5 逐字推理 GPU 利用率异常

- **现象**：GPU 利用率 90% 以上，但功耗仅约 50 W。
- **原因**：每次推理 `bs=1`，GPU 时间被 kernel launch 占据，算力利用率低。
- **处理**：改为一行内批处理（`bs = 该行字数`）。

### 9.6 U-Net 下采样长度必须对齐

- **现象**：`RuntimeError: The size of tensor a (26) must match the size of tensor b (25)`。
- **原因**：1D U-Net 三层下采样（stride=2）要求输入长度是 8 的倍数。
- **处理**：`L = 120`（8 × 15）。

### 9.7 同作者异文本前缀

论文 Sec. 3.3 定义 prefix 为同一作者参考样本的真实 bounding boxes，默认长度 10。附录 A.4 / Table 5 进一步区分：

- **In-Context-gt**：目标行前 10 个真实框；
- **In-Context-other**：同一作者另一条随机文本行的 10 个真实框；
- 两者 ∇1–∇8 几乎一致，说明不要求前缀与目标同文本，只要求同一作者、布局风格一致。

实现时必须对齐 prefix 框序列与 prefix 字符类别序列：前 P 个时间步使用参考行对应字符，生成段再切换回目标字符；不应将参考框直接用于目标字符类别。

当前实现：

- `boxes_from_lstm(..., prefix_boxes, prefix_text)` 支持参考字符序列；
- 官方行级 `infer_line_official.py` 用目标行自身真实框；
- 自定义行级 `infer_line_spec.py` 接收 `boxes + chars` 对齐前缀；
- 页级 `infer_writer_pages.py` 从参考行同时取 `ref_boxes/ref_chars`；
- 找不到官方参考时默认禁止生成；
- 默认保持无 prefix。

### 9.8 空标签导致真实框与预测框错位

- **现象**：`all_datas` 的 `tag` 中存在空字符串。`text = ''.join(tag)` 会使文本变短，而真实框提取未同步过滤空标签，导致后续字符框整体错位；∇7/∇8 为相邻字比值，错位会进一步放大误差。
- **处理**：
  - `evaluate_layout.py` 的参考行解析跳过空标签；
  - 校验 `len(real_boxes) == len(text)`，不满足则跳过该行；
  - 评测使用同一行成对比较，并输出 mean/median/std。

### 9.9 AR/CR 的识别器缺失

- **现象**：论文 AR=0.852、CR=0.857，本地无法计算。
- **原因**：官方发布中缺少的是**评测用文本行识别器**，官方代码中仅有单字内容/风格分类器，`evaluate_line.py` 只生成测试行，官方 README 亦注明部分文件未提供。
- **处理**：README 与 `evaluate_layout.py` 仅报告布局 ∇1–∇8；AR/CR 保留为不可复现项。

## 10. 已知限制

数据缺失的完整原因、处理方式和剩余限制见：[docs/data_missing.md](<docs/data_missing.md>)。文档区分官方数据、重建数据和项目扩展，不将重建结果表述为官方数据。

- **`all_datas.npy` 不是全量**：只有 1219 / 5092 页；无官方行参考的页默认禁止生成。
- **发布版 WPTT 没有字符级笔画索引**：读完后剩余 0 字节，无法精确恢复 `duration` 和字符框。
- **`datas_full.npy`**：官方数据不完整，当前使用 206 位官方数据 + 814 位重建数据。
- **官方行级入口**：`infer_line_official.py` 用目标行自身真实框。
- **页级入口的参考页阻断**：`infer_writer_pages.py` 默认要求目标页能在 `all_datas.npy` 中找到对应的官方页面记录。
  - 判定方式：按整页行文本匹配 `all_datas` 页；无法匹配即视为没有官方参考页。
  - 默认行为：跳过该页，不生成 `page.npy`；计入 `batch_status.json` 的 `blocked_no_reference`，并使进程返回非零退出码。
  - 原因：`all_datas.npy` 只有 1219 / 5092 页，且发布版 `.wptt` 没有字符级笔画索引；缺少官方参考页时无法构造可靠的布局参考。
  - 调试开关：仅 `--allow_no_reference` 会允许无参考回退；该开关不应作为正式批量配置。
  - 适用范围：只影响页级入口；官方行级入口 `infer_line_official.py` 直接使用 `all_datas` 中指定行，不受此页匹配逻辑影响。
- **`evaluate_layout.py` 的 prefix 是同线诊断**：它使用测试行自身前 10 个真实框，并非按作者或行匹配的参考 prefix；结果仅用于布局框诊断，不能作为论文 In-Context 或字迹质量的依据。
- **AR/CR 不可复现**：官方文本行识别器未发布，`evaluate_layout.py` 仅报告 ∇1–∇8。
- **评测使用代理划分**：`all_datas.npy` 未提供官方行级 train/test 划分，默认取最后 200 页；不宜视为论文 200 位测试作者的严格复现。

## 11. 参考文献

```bibtex
@inproceedings{ren2025decoupling,
  title={Decoupling Layout from Glyph in Online Chinese Handwriting Generation},
  author={Minsi Ren and Yan-Ming Zhang and Yi Chen},
  booktitle={The Thirteenth International Conference on Learning Representations},
  year={2025},
  url={https://openreview.net/forum?id=DhHIw9Nbl1}
}
```

## 12. 致谢

- **原论文**：Ren et al., ICLR 2025
- **原代码**：[singularityrms/OLHWG](https://github.com/singularityrms/OLHWG)
- **数据集**：中国科学院自动化研究所 CASIA-OLHWDB 手写数据库
- **预处理数据**：HuggingFace Immortalman12/OLHWD（下载见「5.2 HuggingFace 预处理数据与权重」）

## 13. 许可证

本项目采用 MIT 许可证。
