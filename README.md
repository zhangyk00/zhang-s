# AIGC-Ad-Agent

从零构建的本地优先广告创意 Agent。当前版本把 MVP 0.1 的项目骨架、Brief 数据模型和命令行入口，与 MVP 0.7 的候选 Prompt 生成、评分排序、迭代选择和 JSONL 记录连在一起。早期版本没有可恢复的代码仓库，因此本仓库不声称复刻或验证任何旧版本实现。

## 当前能力

- 校验广告 Brief（产品、受众、卖点、视觉风格和约束）。
- 按确定性规则生成并去重候选 Prompt。
- 对候选池评分、筛选 Top-K，并把每轮选中的 Prompt 作为下一轮父项。
- 选中 Prompt 与父项相同时提前停止，并写入停止原因，避免无变化的空转。
- 追加保存迭代记录，包含评分器、选中 Prompt、父候选和时间。
- 可选本地 CLIP 图文相似度评分。只加载 Hugging Face 本地缓存权重，不会自动下载模型，也不调用付费 API。
- 离线词项重合评分只用于开发冒烟和测试，标记为 `lexical_proxy`；它不是 CLIP，也不能代表图像质量。

## 安装与使用

需要 Python 3.10 或更新版本。Windows PowerShell 下创建隔离环境并安装 CLIP 评分依赖：

```bash
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[clip]"
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; from aigc_ad_agent.cache import model_cache_dir; snapshot_download('openai/clip-vit-base-patch32', cache_dir=str(model_cache_dir()))"
.\.venv\Scripts\aigc-ad.exe doctor
.\.venv\Scripts\aigc-ad.exe validate examples/brief.json
.\.venv\Scripts\aigc-ad.exe candidates examples/brief.json
```

模型约 600 MB，缓存默认放在 `.venv/hf-cache/`。下载只需联网一次；之后 CLIP 评分通过 `local_files_only` 读取本地缓存。NVIDIA GPU 上 PyTorch 安装命令请按 PyTorch 官方安装选择器提供的 CUDA 版本调整；当前项目环境验证使用 `torch 2.14.1+cu130`，能够调用 RTX 5070。

### 离线闭环冒烟

```bash
aigc-ad optimize examples/brief.json --scorer lexical --iterations 3
```

这条命令验证候选生成、词项代理评分、迭代筛选和记录写入。分数不是实验数据，也不代表 CLIP 或实际广告效果。

### 本地 CLIP 评估

安装可选依赖，并提前在本机缓存模型权重：

```bash
python -m pip install -e '.[clip]'
```

每轮每个候选的已生成图片按 `迭代序号_候选ID.png`（也支持 jpg、jpeg、webp）放入同一目录。候选 ID 可以通过 `candidates` 命令查看；迭代 2 的候选从第 1 轮选中的 Prompt 继续派生。然后运行：

```bash
aigc-ad optimize examples/brief.json --scorer clip --image-dir path/to/rendered-images
```

可先离线检查 ComfyUI API 工作流格式和占位符：

```bash
aigc-ad check-workflow workflow-api.json
```

`aigc-ad doctor` 会报告可选依赖、CLIP 模型缓存和本机 ComfyUI 连通性。该命令只读取本地状态，不下载依赖或模型。

可以选择在本机启动 ComfyUI 并提供 API 格式工作流，工作流里至少一个文本输入填 `{{PROMPT}}`：

```bash
aigc-ad optimize examples/brief.json --scorer clip --renderer comfyui --workflow workflow-api.json
```

仓库附带 `examples/comfyui-flux2-klein-api.json`，对应 FLUX.2 Klein AIO 工作流；启动本项目安装的本机 ComfyUI 后可直接试跑：

```powershell
.\.venv\Scripts\python.exe work\comfyui\main.py --listen 127.0.0.1 --port 8188 --offline --disable-partner-nodes
```

另开 PowerShell 窗口运行：

```powershell
.\.venv\Scripts\aigc-ad.exe optimize examples/brief.json --scorer clip --renderer comfyui --workflow examples/comfyui-flux2-klein-api.json
```

当前本机验证使用 ComfyUI 0.50.0 和 [SeeSee21/FLUX.2-klein-4B-AIO](https://huggingface.co/SeeSee21/FLUX.2-klein-4B-AIO) 的 NVFP4 checkpoint（约 5.7 GB）。模型卡标注 Apache-2.0，并注明它是 Black Forest Labs FLUX.2 Klein 4B 的单文件重打包；使用者仍应自行阅读模型卡和许可证。该模型可生成海报图，但图中文字可能错乱；项目目前只根据图文 CLIP 相似度筛选，不做文字 OCR 或商业效果判断。

渲染器仅接受 `localhost`、`127.0.0.1` 或 `::1` 的 HTTP 地址；每个候选会自动渲染到 `work/rendered/`，随后由本地 CLIP 评分并进入排序和下一轮。也可使用 `--comfyui-url` 指定其他本机端口。ComfyUI、生成模型和工作流需要用户自行准备，本项目不会替你下载它们。没有 ComfyUI 时，可以继续使用上面的预渲染图片目录模式。

CLIP 模式需要真实候选图片和本地缓存的评分模型；缺少其中任一项都会报错，不会伪造分数或尝试联网下载。评分会记录 CLIP 的输入 token 数和是否触发 77-token 截断。CLIP 相似度只能作为图文匹配信号，不能单独证明广告质量、转化率、文案可读性或事实准确性。

## 测试

```bash
python -m unittest discover -s tests -v
```

测试覆盖 Brief 校验、候选确定性与去重、迭代父子链、JSONL 追加，以及 CLIP 缺少图片时的显式失败。测试不加载模型、不生成图像、不调用外部服务。

## 目录

```text
src/aigc_ad_agent/  核心数据模型、候选生成、评分、优化器、记录和 CLI
tests/              自动化测试
examples/           示例 Brief
```
