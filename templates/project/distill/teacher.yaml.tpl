# 教师配置（离线蒸馏用）。
#
# 这里只写环境变量名，绝不写真实密钥（AGENTS §2.1 #1）；密钥放环境变量或 .env。
#
# provider 取值：deepseek / qwen / openai / anthropic / vllm / ollama
# anthropic 走 Messages API（x-api-key + anthropic-version），无内置单价，必须写 pricing:
# 内置单价（每 100 万 token，随 ftflow distill plan 一起输出，来源与核验日期也在那里）：
#   deepseek  输入 0.14 / 输出 0.28 USD   https://api-docs.deepseek.com/quick_start/pricing
#   qwen      输入 0.8  / 输出 2（思考模式 8）CNY  https://help.aliyun.com/zh/model-studio/qwen-plus
#   openai    输入 2.50 / 输出 10.00 USD    https://platform.openai.com/docs/pricing（数字取自第三方比价页，需与官方页复核）
#   vllm / ollama  本地自托管，不产生教师账单
# 价格过时或换供应商时，取消下面 pricing 段的注释并覆盖（source 与 verified_on 写清楚）。
provider: {{TEACHER_PROVIDER}}
# deepseek-chat / deepseek-reasoner 已于 2026-07-24 退役并映射到 deepseek-v4-flash；
# 换模型或换网关时同时改 model 与 base_url，并核对上面的单价。
model: {{TEACHER_MODEL}}
base_url: {{TEACHER_BASE_URL}}
api_key_env: {{TEACHER_API_KEY_ENV}}
params:
{{TEACHER_PARAMS}}
# pricing:
#   input_per_million: 0.14
#   output_per_million: 0.28
#   currency: USD
#   source: https://api-docs.deepseek.com/quick_start/pricing
#   verified_on: "2026-11-04"
timeout_s: {{TEACHER_TIMEOUT_S}}
# 评委走独立模型时（Spec 的 distill.verify.judge.enabled=true），评委可以换供应商：
# judge:
#   base_url: https://dashscope.aliyuncs.com/compatible-mode/v1
