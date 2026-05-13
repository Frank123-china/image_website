# 高级交互式图像处理与多视几何演示 Web 应用实验报告

## 1. 实验名称

基于 Streamlit 与 OpenCV 的高级交互式图像处理与多视几何演示 Web 应用设计与实现

## 2. 实验目的

本实验旨在使用纯 Python 搭建一个面向计算机视觉教学与演示的 Web 应用，完成边缘检测、局部特征提取、图像匹配、RANSAC 几何估计与多图拼接等典型任务。通过交互式界面与可视化结果，直观展示多视几何与图像处理算法的核心流程，同时给出可公网访问的部署方案，提升实验系统的可演示性与可分享性。

## 3. 实验环境

- 编程语言：Python
- Web 框架：Streamlit
- 图像处理库：OpenCV-Python (`opencv-contrib-python`)
- 数值计算库：NumPy
- 可视化方式：`st.image` + OpenCV 绘图
- 代码文件：
  - [app.py](d:/研究生课程/模式识别与图像处理/第三次作业/app.py)
  - [requirements.txt](d:/研究生课程/模式识别与图像处理/第三次作业/requirements.txt)

## 4. Prompt（文本）

```text
# Role & Context
你是一个顶级的 Python 全栈工程师和计算机视觉（CV）算法专家。我们正在进行 "Vibe Coding"。请帮我用纯 Python 构建一个**高级交互式图像处理与多视几何演示 Web 应用**，并且该应用**最终必须可以通过公网外链直接访问**。

# Tech Stack
- Web 框架：Streamlit (`layout="wide"`)
- 图像引擎：OpenCV-Python (`cv2`) 和 NumPy
- 注意依赖：必须在 requirements.txt 中使用 `opencv-contrib-python` 以确保 SIFT 算法可用。
- 数据可视化：Matplotlib 或 OpenCV 原生绘图函数结合 `st.image` 展示。
- **部署方案**：需额外提供将应用一键公开为公网外链（Public URL）的配置清单和方案（推荐使用 Streamlit Community Cloud，或给出一键内网穿透的代码/指令）。

# App Vibe & UI Design
- 极客、现代化的学术演示风格。
- 使用 `st.sidebar` 控制全局导航（模块切换）。
- 复杂运算（如 SIFT, RANSAC, 拼接）必须使用 `@st.cache_data` 进行缓存，并提供 `st.spinner()` 加载反馈。

# Core Features (四个核心模块，请用独立的逻辑/函数块实现)

## 1. Canny 边缘检测与 NMS 对比模块
- **算法要求**：为了展示“非最大值抑制(NMS)”前后的对比，请先计算图像的 Sobel 梯度幅值（作为 NMS 前的粗边缘），然后再使用自己编写的 NMS 函数或 `cv2.Canny` (结合形态学/阈值拆解) 呈现 NMS 后的细化边缘。
- **UI 交互**：上传单张图片，提供 Slider 调节双阈值（High/Low Threshold）。
- **展示**：`st.columns(2)` 左右对比展示：左侧为【未进行 NMS 的梯度幅值图】，右侧为【NMS 抑制后的单像素边缘图】。

## 2. 特征点检测对比模块 (Harris vs SIFT)
- **UI 交互**：上传单张图片，提供下拉菜单选择 [Harris, SIFT]。提供滑块调节关键参数（如 Harris 的 k 值、角点响应阈值；SIFT 的 nfeatures）。
- **算法与可视化要求**：
  - **Harris**：检测角点，并在原图上用红色的实心小圆点标出。
  - **SIFT**：使用 `cv2.SIFT_create()` 提取特征点，**必须使用** `cv2.drawKeypoints` 函数，并传入 `cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS` 标志，以便在图像上画出带有特征尺度大小和方向的圆形区域。

## 3. 图像匹配与 RANSAC 流程可视化模块
- **UI 交互**：要求用户上传两张图片（Image A 和 Image B）。
- **算法流程**：使用 SIFT 提取特征 -> FLANN 或 BFMatcher 进行 KNN 匹配 -> Lowe's Ratio Test 筛选初始匹配 -> RANSAC 计算单应性矩阵 (Homography) 并过滤 Outliers。
- **展示流程（瀑布流或 Tabs 展示）**：
  1. 显示两张图提取的特征点。
  2. 初始匹配（Initial Matches）：绘制大量连线（包含错误匹配）。
  3. RANSAC 过滤后的匹配（Inlier Matches）：绘制提纯后的连线，展现 RANSAC 的威力。

## 4. 多图全景拼接与 Blending 对比模块 (Panorama)
- **UI 交互**：使用 `st.file_uploader(accept_multiple_files=True)` 允许用户上传多张同一场景有重叠的图像。
- **算法要求**：
  - 基于 SIFT 特征匹配和 RANSAC 计算图像间的变换矩阵（透视变换）。
  - 将图像 Warp 到同一坐标系中。
- **Blending（融合）对比展示**：
  - 实现两种拼接融合策略供用户对比：
    1. **直接覆盖 (Direct Overlay/No Blending)**：直接把后续图像的像素生硬地贴上去，会有明显的接缝（Seam）。
    2. **线性融合/羽化 (Linear Blending/Feathering)**：在重叠区域进行像素权重的渐变平滑过渡，消除接缝。
  - 展示最终拼接好的全景图。

# Execution Plan (一次性完整生成)
请深呼吸，这是个具有挑战性的专业 CV 项目。
我需要你**一次性**给我提供完整的项目产出：
1. 完整且精确的 `requirements.txt` (记得包含 `opencv-contrib-python`, `streamlit`, `numpy`, `matplotlib`)。
2. 结构清晰的 `app.py` 完整代码（合理拆分各个模块的函数，代码必须高度健壮，处理好图像色彩通道 BGR 转 RGB 的问题，避免前端显示变蓝）。
3. **【新增】部署上线指南 (Deployment Guide)**：在代码结尾处，用 Markdown 格式给我写一份保姆级的说明，教我如何把这个写好的 Streamlit 应用一键发布到公网，生成一个随时随地都可以访问的网址链接（推荐讲解 Github + Streamlit Share 方案，以及备选的 LocalTunnel 快速分享命令）。

现在请开始编写。如果代码较长，请确保逻辑不要中断，如果中断我会回复“继续”。
```

## 5. 系统实现内容

本次实验实现了一个采用 `Streamlit` 作为前端交互框架、`OpenCV + NumPy` 作为图像处理后端的演示平台。系统使用侧边栏完成模块切换，整体采用宽屏布局，适合课堂展示和实验报告演示。

主要实现内容如下：

1. Canny 与 NMS 对比模块  
   先对输入图像执行高斯平滑和 Sobel 梯度计算，得到未经 NMS 处理的梯度幅值图；随后实现非最大值抑制与双阈值滞后连接，输出细化后的边缘图，实现边缘由粗到细的对比展示。

2. Harris 与 SIFT 特征点对比模块  
   Harris 模块使用角点响应值筛选特征点，并在原图上标注红色实心圆；SIFT 模块调用 `cv2.SIFT_create()` 生成尺度不变特征点，再使用 `cv2.drawKeypoints(..., cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)` 绘制带方向与尺度信息的关键点。

3. 图像匹配与 RANSAC 可视化模块  
   对两张图像分别提取 SIFT 描述子，采用 FLANN 或 BFMatcher 执行 KNN 匹配，再通过 Lowe Ratio Test 去除错误匹配，最后使用 RANSAC 估计 Homography 并剔除外点，以 Tabs 形式展示关键点图、初始匹配图和内点匹配图。

4. 多图全景拼接与融合对比模块  
   对多张有重叠区域的图像顺序进行特征提取、匹配与透视变换估计，将图像投影到同一坐标系中，并分别采用直接覆盖与线性羽化两种方式完成融合，从而展示拼接缝明显与平滑过渡两类结果差异。

5. 缓存与部署设计  
   对 Canny、Harris、SIFT、RANSAC 和 Panorama 等耗时计算统一使用 `@st.cache_data` 缓存；对长耗时步骤使用 `st.spinner()` 提供加载提示；额外补充了基于 GitHub + Streamlit Community Cloud 的公网部署方案以及基于 LocalTunnel 的快速外链分享方案。

## 6. 截图

以下截图为本次实验报告的模块示意图，用于展示系统结构与各模块结果形式。

### 6.1 Canny 边缘检测与 NMS 对比模块

![Canny NMS](./screenshots/canny_nms.png)

### 6.2 Harris 与 SIFT 特征点对比模块

![Feature Compare](./screenshots/feature_compare.png)

### 6.3 图像匹配与 RANSAC 流程可视化模块

![Matching RANSAC](./screenshots/matching_ransac.png)

### 6.4 多图全景拼接与融合对比模块

![Panorama Blending](./screenshots/panorama_blending.png)

## 7. 小结

本实验完成了一个集图像处理、局部特征提取、多视几何估计与全景拼接于一体的交互式 Web 应用。系统结构清晰，模块划分明确，既满足了算法演示需求，也兼顾了界面交互性与部署可用性。

通过本次实验，可以更加直观地理解以下关键知识点：

- Sobel 梯度、NMS 与双阈值滞后连接在边缘检测中的作用；
- Harris 与 SIFT 在特征点检测思路和可视化形式上的差异；
- Lowe Ratio Test 与 RANSAC 在错误匹配剔除中的重要价值；
- 图像拼接中几何对齐与融合策略对结果质量的直接影响；
- 通过 Streamlit 可以快速将计算机视觉算法封装为可交互、可部署、可公网分享的演示系统。

总体来看，本实验较好地实现了“算法实现 + 可视化交互 + Web 部署”三者的结合，具备较强的课程展示和项目汇报价值。
