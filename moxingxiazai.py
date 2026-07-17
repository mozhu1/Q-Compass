from modelscope.hub.snapshot_download import snapshot_download

model_dir = snapshot_download('qwen/Qwen3-VL-8B', revision='v1.0.0')
print(f"模型已下载至：{model_dir}")
