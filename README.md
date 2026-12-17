# Project 4: Multimodal Retrieval

OpenCLIP ViT-B-32 图像/文本编码与检索练习，包含 NumPy 前向实现、十组演示数据检查，以及 FastAPI 本地网页演示。

## Environment

- Python 3.13
- NumPy 2.4.4
- Pillow 12.2.0
- FastAPI 0.168.1
- Uvicorn 0.58.0
- Jinja2 3.1.6
- python-multipart 0.0.34
- Matplotlib 3.11.2

无需 GPU，全部本地运行，无需联网。

## Install

```powershell
python -m pip install -r requirements.txt
python -m pip install fastapi uvicorn jinja2 python-multipart matplotlib

```

## Files
 - image_encoder.py：图像塔，完成 TODO-01 至 TODO-06

 - text_encoder.py：文本塔，完成 TODO-07

 - clip.py：相似度与对比损失，完成 TODO-08、TODO-09

 - app.py：FastAPI 本地网页应用

 - templates/index.html：左右两栏前端页面

 - openclip.npz：完整图像/文本参数与 BPE merges

 - demo_data/：十组演示案例与图片


## Check
```powershell
python -B test.py --check
```
预期输出：
```powershell
PASS: image/text embeddings agree with teacher FP32 reference
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```
 ### Text → Image
```powershell
python -B test.py --text "a panda"
```
 - 预期返回熊猫图：
demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg

### Image → Text
```powershell
python -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
```
预期输出：
```powershell
caption: A panda relaxing at the Chengdu Research Base of Giant Panda Breeding.
headline: In Chengdu, Finding Peace in Parks and Heat in Cuisine
```
### Interactive
```powershell
python -B test.py --interactive
输入文字或图片路径，输入 q 退出。
```

## Output Results

```powershell
python -B test.py --text "a basketball player" --output results
```

生成：

```text
results/text/01.jpg
results/text/01.txt
results/text/results.json
```

## Web App

```powershell
python -m uvicorn app:app --reload --port 8000
```

浏览器打开：

```text
http://127.0.0.1:8000
```

页面左右两栏：

- 左侧 **Text → Image**：输入文字，返回 Top 匹配图片、caption、headline、分数和柱状图
- 右侧 **Image → Text**：上传图片，返回 Top 匹配 caption、headline、分数和柱状图

建议测试：

```text
a panda
ice cream
vintage car
```

上传 `demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg` 可验证图搜文返回熊猫 caption。

## Notes

- 演示包只有 10 张图，查询词不在图库中时返回的是十张里分数最高的项，属于预期行为
- 本次为本地演示，未部署公网
- 模型权重使用 `openclip.npz`，不要用 P1 的仅图像权重替换