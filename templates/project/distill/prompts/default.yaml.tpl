# 教师提示词模板。
# version 决定 prompt_version：它进 trace、进缓存键。改了模板就要改 version，
# 否则旧缓存会被当成新样本复用（PRD US-DISTILL-003）。
# {input} 是种子问题的占位符，合成时替换成该条种子文本。
version: prompt-v1
system: |
  你是数据合成教师。任务是回答用户的问题，产出可核查的思考过程与最终答案。
  项目目标：{{GOAL}}
  要求：先给推理，再给结论；结论要能独立成立，不依赖上文。
template: |
  {input}
