# Motion Beat Editor · 视频事件定位与片段导出

## 项目定位

Motion Beat Editor 是一个本地视频工具。首版从固定机位的卧推录像中找到指定推举，返回原片时间码并导出前后几秒。产品路线见[实现方向报告](docs/product/视频事件定位与片段导出产品实现方向报告.md)。

## 使用场景

| 场景 | 要查找的素材或事件 | 阶段 |
|---|---|---|
| 健身视频 | 找到指定次数的卧推顶点，导出前后几秒 | 第一版验证 |
| 多段视频 | 跨文件查找已标记的动作与高光 | 后续候选 |
| 个人照片 | 按自然语言查找原图，与视频共用搜索入口 | 后续候选 |

第一版用卧推验证动作序号、顶点偏差和截取范围。配乐对齐是已有实验。选点方式与验证边界见[技术方案](docs/technical/architecture.md)。

## 协作分工

- ChatGPT：负责产品调研、访谈提纲、访谈记录整理、用户反馈归纳和产品决策材料。
- Codex：负责项目资料库维护、技术方案整理、代码开发、测试与进度记录。
- **Base（项目负责人）** 提供真实使用场景和测试素材，决定产品范围和技术方案，参与测试并负责最终验收。开发过程中理解核心实现，练习独立运行测试和排查问题。
- 三方以本目录的项目资料为准，将重要判断写入对应文档。

## 工作方式

1. 先在 `docs/progress.md` 更新当前状态和下一步。
2. 调研材料放在 `docs/research/`，产品判断放在 `docs/product/`。
3. 技术实现和任务交接放在 `docs/technical/`，测试安排放在 `docs/testing/`。
4. 尚未确认的内容保留为空或明确标记为“待确认”，不补写假设性结论。
5. `sources/` 是同步项目资料，只读使用，不编辑、移动或删除。
6. 在关键代码用简短中文注释解释算法、设计取舍和容易出错的地方，方便 Base 阅读与调试。变量名和命令仍用英文。

## 当前阶段

本地网页支持导入 MP4、点选或框选目标后定位、逐帧修正、左右对照和导出。用 V01 可以比较自动候选 `8.321667` 秒与 Base 选择的 `8.888333` 秒。大模型工具调用是下一阶段。细节见[验证记录](docs/research/卧推动作卡点基线.md)。

## 本地网页怎么运行

在项目根目录打开 PowerShell。安装 Python 3，并确保 `ffmpeg` 和 `ffprobe` 在 `PATH` 中。首次运行时，在项目下创建虚拟环境并安装依赖。

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-web.txt
.\.venv\Scripts\python.exe -m uvicorn src.web_app:app --host 127.0.0.1 --port 8765
```

打开 [本地编辑器](http://127.0.0.1:8765)。导入固定机位的卧推 MP4，填写推举序号，再点「定位动作」。杠铃片模式先尝试在首帧选盘心。开头看不清时，程序会往后找首个通过跟踪验证的起点，并从这里计数。画面始终无法稳定跟踪时，可手动点盘心或框住附近纹理。杆身模式需要框住完整上下活动范围。

- **重选跟踪目标**：点「重新点选」或「重新框选」，在已有起点重新选目标。推举序号沿用原来的计数范围。
- **镜头移动补偿**：杠铃片模式根据背景的共同移动估计镜头变化，用校正后的盘心轨迹判断推举。
- **遮挡后恢复**：杠铃片跟丢后，程序先尝试自动找回。遮挡后的结果标为可见候选，可从右侧预览直接点「导出候选 MP4」。出现「查看候选画面并重选」时，可跳到程序提示的画面重新点选或框选。也可以拖到目标清楚的一帧，用「从当前帧选起点」重新计数；预览和导出使用原片时间。
- **修正并导出**：用「用当前帧」或逐帧按钮调整截取中心，确认右侧预览后导出。处理文件保存在本地 `data/web_editor/`。

想学习接口时，打开 [本地 API 文档](http://127.0.0.1:8765/docs)，先调用 `POST /videos`，再用它返回的 `video_id` 请求 `POST /events/query`。修改推举序号，观察响应里的候选时间和错误提示。

运行当前网页和定位脚本的测试。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_web_app.py' -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_probe_bench_alignment.py' -v
```

## 命令行验证

命令行仍可单独运行，用来复查追踪和音频实验。运行环境需要 Python、NumPy、FFmpeg 和 ffprobe。

- `src/probe_bench_alignment.py` 支持用 `--plate-box` 框选首帧的杠铃片，或用 `--roi` 指定整段视频里杆身的活动区域。它会输出推举候选时间，支持截取事件片段和配乐对齐两种导出方式。
- `src/probe_audio_onsets.py` 查找选定时间附近明显的声音起始点，供试听和选择。

例如在项目根目录，将 `$video` 设为本地 V03 的路径后运行：

```powershell
.\.venv\Scripts\python.exe src\probe_bench_alignment.py $video --plate-box 866 242 68 76 --rep 3 --clip-around 2 2 --output '.\data\bench_press\event-preview.mp4'
```

`--plate-box` 的四个数依次是原视频首帧中框的左边、上边、宽度和高度，换视频时按可见部位重新选择。`--clip-around 2 2` 表示在候选时刻前后各取两秒。只看截取区间时可以省略 `--output`。

## 历史调研（本地）

U01–U03 的相册访谈和照片检索实验作为历史资料在本地保存。当前卧推剪辑需求和定位效果见[视频验证记录](docs/research/卧推动作卡点基线.md)。

## 目录说明

```text
docs/
├── research/    调研招募、访谈记录、用户反馈
├── product/     PRD、产品决策
├── technical/   技术方案、开发任务交接
├── testing/     测试计划
└── progress.md  项目状态与下一步
```

