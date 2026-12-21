# LLM Inference Analyzer — Web Wrapper

对 `skills/llm-inference-analyzer` 的只读封装：列举/搜索已生成的分析报告，缺失时调用 skill 脚本生成并缓存（key = model ID + lang，固定默认参数）。不修改 skill 内任何代码。

## 本地运行

```bash
cd webapp
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python import_existing.py     # 可选：导入 html_output/ 里已有的报告
DEV_MODE=1 .venv/bin/python app.py      # http://localhost:8000，免登录（身份=dev）
```

## 模型架构画布

在报告首页选择「模型架构」，或直接打开报告的 `#forward` 链接。已有的缓存报告会先显示旧版，后台更新完成后刷新即可。未能生成计算图时，默认打开原有的分析页。

- 滚轮缩放，拖动空白区域平移，拖动卡片调整布局。按 `0` 适应全图，按 `/` 搜索，按 Esc 返回。双击节点或点箭头展开，顶部面包屑可以返回。
- 在 Qwen3-32B 中展开「解码器堆栈 → 自注意力 → 注意力计算」。点击连线查看生产者、消费者和张量形状。Prefill 默认取 128 个 token。切换到 Decode 后，上一步的长度计入历史，当前输入变为 1。修改 B、S、P 或保留的 logits 位置数 K，可在符号与具体数值间切换。
- 源码流按 Python 语句的读写关系自动连线。点击节点可查看行号、原函数和可解析的被调函数。若一条语句对应多个张量操作或候选函数，详情会列出可选项。不同分支可能互斥，跨文件调用、动态分派和原地修改可能无法完全解析。

### 源码与维度

`analyzer/forward_source.py` 根据模型的 `model_type` 和 `architectures` 查找 Transformers 的 `modeling_*.py`，用 Python AST 解析前向函数及同文件调用。无需下载模型权重或导入 PyTorch，画布不会执行仓库提供的模型脚本。

1. 可通过 `TRANSFORMERS_MODELS_DIR` 指定本地的 `src/transformers/models` 目录。设置后只使用此目录。用 `TRANSFORMERS_SOURCE_REF` 指明对应的发行标签或 40 位提交，以生成行号链接并区分报告缓存。报告会内嵌提取到的函数，部署时应选择允许向报告读者提供的源码。
2. 未指定目录时优先使用当前 Python 环境的 Transformers。缺少对应文件时尝试从 Hugging Face Transformers 的 GitHub 仓库获取固定版本 `v4.57.1`。设置 `TRANSFORMERS_OFFLINE=1` 可以禁用该下载。生成器仍需可访问模型配置和权重元数据。
3. `analyzer/forward_graph.py` 为 Qwen3、Qwen3-MoE、Llama、Mistral、DeepSeek-V3 的兼容文本生成实现提供形状规则。源码定位与配置推导分别处理。有源码但规则不匹配时保留静态依赖图，未知形状标为 `?`。缺少源码时仅对已知结构显示配置估算。

形状描述 eager 注意力、完整动态 KV 缓存下的逻辑张量，尚未按 TP/PP 分片。融合内核可能省略中间结果，滑窗缓存长度也可能不同。单个专家的 token 数 Tₑ 由真实路由决定。画布不执行推理，无法测量实际时延或显存。

从 `webapp` 运行离线测试。设置本地源码目录和对应的 `v4.57.1` 标签可同时检查五种模型的源码映射。交互测试需要 Node.js 或 JavaScriptCore，通过模拟 DOM 测试事件处理。

```bash
cd analyzer
python3 -m unittest discover -p 'test_forward*.py' -v
```

## 生产部署（HF OAuth）

1. 在 <https://huggingface.co/settings/applications> 创建 OAuth App：
   - Redirect URL: `https://<你的域名>/auth/callback`
   - Scopes: `openid profile`
2. 环境变量：

| 变量 | 说明 |
|---|---|
| `HF_OAUTH_CLIENT_ID` / `HF_OAUTH_CLIENT_SECRET` | OAuth App 凭证 |
| `BASE_URL` | 公网地址，如 `https://analyzer.example.com` |
| `SESSION_SECRET` | 随机串，cookie 签名（`openssl rand -hex 32`） |
| `ADMIN_USERS` | 可看 `/stats` 的 HF 用户名，逗号分隔（不设 = 任意登录用户可看） |
| `MAX_REPORTS` | 缓存报告上限，LRU 淘汰（默认 500） |
| `GENERATES_PER_HOUR` | 每用户每小时生成次数上限（默认 20） |

```bash
# 先填好这几个变量（建议存进 .env 或启动脚本，SESSION_SECRET 生成一次后固定，
# 否则每次重启所有用户都要重新登录）
export HF_OAUTH_CLIENT_ID="<OAuth App 的 client id>"
export HF_OAUTH_CLIENT_SECRET="<OAuth App 的 client secret>"
export BASE_URL="https://<域名>"              # 必须与 HF OAuth App 的 redirect URL 前缀一致
export SESSION_SECRET="$(openssl rand -hex 32)"  # 生成一次，之后固定复用

docker build -f webapp/Dockerfile -t llm-inference-analyzer-web .   # 在仓库根目录执行
docker run -d -p 8000:8000 -v analyzer-data:/app/webapp/data \
  -e HF_OAUTH_CLIENT_ID -e HF_OAUTH_CLIENT_SECRET \
  -e BASE_URL -e SESSION_SECRET \
  llm-inference-analyzer-web
```

`-e VAR`（不带 `=值`）表示把当前 shell 里同名环境变量原样传入容器，所以上面 export 之后无需再改 docker 命令。HF OAuth App 的 redirect URL 需登记为 `${BASE_URL}/auth/callback`（HF 支持登记多条，切域名时追加即可）。

当前生产环境的实例信息、SSM 登录方式、重新部署与运维手册见 `webapp/deploy.md`（含敏感信息，不入 git）。

## 设计要点

- **首页列表/搜索免登录；打开报告与生成均需 HF 登录**：未登录点开报告会经 OAuth 跳转后回到原报告页。OAuth 只取 username 做统计与限流，永不经手用户 token。
- **护栏**：model ID 正则校验；生成前 HEAD `config.json`（不存在/gated 直接拒绝，不进队列）；每用户限流；缓存 LRU 上限。服务器不设 `HF_TOKEN`，gated 模型不支持。
- **后台生成 + 轮询**：`POST /api/generate` → `GET /api/tasks/{id}`（2s 轮询）→ 完成跳转 `/reports/{slug}.html`。同一 model+lang 的并发请求合并到同一任务。
- **统计**：`/stats`（JSON）按用户/动作聚合 `access_log`（login/view/generate）。
- 强制重新生成：`POST /api/generate` 带 `"force": true`（skill 升级或模型 config 更新后用）。
