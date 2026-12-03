# 桦坡村 · Unity 6 / URP 移交

源为阶段 5 的 `04_master/birchfold_master.blend`，不是 5.5 的 v2。此包是可重建的源数据，不是 Unity 工程或已装配的 `.unity` 场景。复制整个目录，保持 `models/` 与 `textures/` 的相对位置。所有坐标单位为米。

## 先对齐地形和水

1. 新建 Terrain，Heightmap Resolution 设为 513。导入 `terrain/terrain_carved_513.raw`，16-bit、Windows / Little Endian、513×513。`terrain/terrain_meta.json` 的 `unity_size` 是 TerrainData.size，`unity_origin` 是 Terrain GameObject 世界位置。不能把 Terrain 高度随手设为 100，也不要把根 Y 置零。
2. RAW 第一个 uint16 是**西南角**。数组 `[z,x]` 行向北、列向东。通过 API 读入时 `h[z,x] = (raw[2*i] | raw[2*i+1]<<8) / 65535f`，`i=z*513+x`，然后 `terrainData.SetHeights(0,0,h)`，不再垂直翻转。PNG 的首行则是**北**、Unity 纹理 v=0 在南，不能把 PNG 当 RAW 用。权重图关闭 sRGB、Wrap=Clamp、禁有损压缩。五张独立权重不是归一化的 TerrainLayer splatmap；叠合后再给各层归一化，陡坡露岩可作覆盖层。
3. **所有 FBX（包括水）**：Model Importer → **Bake Axis Conversion 开启、Scale Factor=1、Convert Units 开启**。按此配置，Blender 世界 `(x,y,z)` → Unity `(x,z,y)`。默认关闭 Bake Axis Conversion 会使水平两轴在本导出组合下反向。不要补转 90° 或镜像模型。水网格已包含其真实位置，放在世界 `(0,0,0)`，旋转为单位、缩放为一。用元数据中的 spring / site_05 / outlet 探针核验溪流；泉在东北，出口在南缘。
4. 水材质用顶点颜色的线性 **R** 混合清澈色和深紫色；关闭 Mesh Compression 及会丢弃 Color 的网格优化。**G** 保留母版原始染料浓度，若要还原母版下游稀释则改读 G。不要把陆地污染 PNG 直接贴在水面上。

## 模型与材质

- `material_manifest.json` → `models[]`：`name` 是布点表引用键，`fbx` 是模型路径，`materials[]` 的 `slot` 是导出时的材质槽，`name` 是 FBX 材质名。Unity 可重新排列子网格（农舍 A 已实测），在 Model Importer 的材质重映射中按 **`name`** 绑定，不要按数组索引或 Blender 原材质名猜贴图。
- URP/Lit：Base Map 使用 `base_color`（sRGB）；`normal` 选 Texture Type=Normal map，OpenGL/+Y，勿翻绿通道；`roughness`、`metallic_map` 为线性数据。URP 用 **Smoothness=1−Roughness**：Shader Graph 直接用 One Minus；标准 Lit 则把 Metallic 写 R、Smoothness 写 A 后作为 Metallic Map，Smoothness 滑块设 1。Alpha Clip 使用含透明通道的叶片彩色图；打开 Alpha Clipping，设置 `cutoff`，双面材质设置 Render Face=Both。需要独立遮罩时使用 `alpha`。
- `emission` 贴图作为 sRGB 导入，启用 Emission，以 `emission_strength` 为线性倍数。不要对同一张图二次烘焙光照。暖窗、灯芯和碎片材质分别有自己的槽；窗玻璃透射与水体等 Blender 特效不是在 URP/Lit 中一比一对应。
- 叶片彩色 RGBA 可直接用于普通 Lit。还原逐枝梢的色调差异时，按 `shader_recipe` 使用另存的原始纹理、阈值和坡度；保留模型自带的 UV1 和顶点颜色，不要自动生成 UV1 覆盖原数据。远景的视距散射是视角相关效果；用 Unity 场景雾重新标定，烘焙材质不含可互动的大气。

## 摆放与实例

- `data/unity_placements.json`：建筑、六站、散布之外的手摆植被与道具，以及可选远山。先用 `asset` 找原型，再用 `site_id` / `source_collection` 归组。不要给 FBX 根重复施加物件原先的偏移。
- `data/unity_scatter_instances.json`：按原型分组，每行 `[x,y,z,rx,ry,rz,sx,sy,sz]`。位置、旋转、缩放是 **Blender 世界 TRS**。旋转为 XYZ 弧度，列向量矩阵 `M=T·Rz·Ry·Rx·S`。定义交换 Y/Z 的齐次矩阵 `H`，则 Unity 放置矩阵 `H·M·H`；不要直接 `Quaternion.Euler(rx,ry,rz)`。复用原型而非合网格，地被用分区/实例绘制，不建议创建 34 万个独立 GameObject。
- `data/scene_reference.json` 保留原镜头与灯光参数作为参考，Blender 灯光能量与 Unity 强度不可直接互换。`data/qa_stage7.json` 为实际包的验证结果。原雕刻网格采至 513²，窄于采样间隔的溪岸细节会平滑；量化误差不是地形降采样误差。
