# 运动视频创作助手

## 项目定位

这是 ChatGPT 与 Codex 共用的项目资料库。当前方向是运动视频创作助手，第一版聚焦卧推视频：定位杠铃推到最高点的时刻，让用户选择音乐重拍，确认对齐后预览并导出短片。

Base 已确认这一方向，见[产品决策 D003](docs/product/产品决策记录.md)、[MVP 需求](docs/product/PRD.md)和[技术方案草案](docs/technical/architecture.md)。目前尚未取得用于本项目的视频、音乐和人工标注，也未开始视频功能开发。先验证动作顶点与节拍定位，再决定完整应用实现。产品判断以真实行为和实测为依据。

## 协作分工

- ChatGPT：负责产品调研、访谈提纲、访谈记录整理、用户反馈归纳和产品决策材料。
- Codex：负责项目资料库维护、技术方案整理、代码开发、测试与进度记录。
- 双方：共享本目录中的资料，重要判断写入对应文档，避免只停留在聊天记录中。

## 工作方式

1. 先在 `docs/progress.md` 更新当前状态和下一步。
2. 调研材料放在 `docs/research/`，产品判断放在 `docs/product/`。
3. 技术实现和任务交接放在 `docs/technical/`，测试安排放在 `docs/testing/`。
4. 尚未确认的内容保留为空或明确标记为“待确认”，不补写假设性结论。
5. `sources/` 是同步项目资料，只读使用，不编辑、移动或删除。

## 当前阶段

待 Base 审阅技术方案草案，并提供一段可本地使用的卧推视频、一段可用于演示的音乐、目标顶点与重拍的人工时间码，以及手动剪辑的步骤和耗时。首轮先做可行性实验；最终至少用三段真实片段检查识别误差、漏检与人工修正次数。

## 历史照片检索实验

此前的照片搜索方向已归档，见[历史需求](docs/product/PRD-照片搜索-归档.md)。首轮使用 [SigLIP 2 Base](https://huggingface.co/google/siglip2-base-patch16-224) 在本地 20 张不同图片上测试。固定查询的目标排名分别是：Leclerc 第 14、法拉利第 6、16 第 4、中文画面描述第 13。关键查询尚未达标，详见[实验记录](docs/testing/retrieval_experiment.md)。

实验脚本为 `src/probe_retrieval.py`。本机使用 Python 3.13 虚拟环境；先从 [PyTorch 官方 CUDA 源](https://download.pytorch.org/whl/cu128)安装 `torch`，再安装 `requirements-retrieval.txt`。模型权重缓存设在项目目录 `.cache/huggingface`，自选照片放在已忽略的 `data/retrieval_images/`。示例运行命令：

```powershell
$env:HF_HOME = 'D:\AI_learning_making\.cache\huggingface'
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe src\probe_retrieval.py --source docs\research\assets --source data\retrieval_images --target docs\research\assets\leclerc-wallpaper-example.jpg --query Leclerc --query 法拉利 --query 16 --query '红色赛车前弯腰的车手'
```

首次运行前不要设置 `HF_HUB_OFFLINE`，以便下载模型。运行结果只显示匿名图片编号和目标排名，不输出私有照片文件名。

## 目录说明

```text
docs/
├── research/    调研招募、访谈记录、用户反馈
├── product/     PRD、产品决策
├── technical/   技术方案、开发任务交接
├── testing/     测试计划
└── progress.md  项目状态与下一步
```

