# 第 8 阶段：可进入建筑与远山壳 · Unity 6 / URP

这是 FBX 与材质交接包，不会修改场景、创建运行时代码或接管相机。把本目录连同 `textures/` 整体导入。FBX 使用米制、`-Z Forward / Y Up`。ModelImporter 保持 Scale Factor=1、Convert Units 与 Bake Axis Conversion 开启、Preserve Hierarchy 开启；不要再旋转 90°、再乘 100 或居中模型。

## 两栋建筑

- 用教堂样板替换旧 `Asset_Wooden_Church`，用农舍样板替换 01 调查站的 `Asset_Farmhouse_A`。复制旧模型的本地 TRS（包括随机/实例缩放），**移除或禁用旧建筑封住整个室内的 BoxCollider**。保留原有调查点、触发事件等非建模节点。导出默认关门、屋顶完整。
- 五个网格直接挂在建筑根下。`EXT_Foundation_Floor` 是基座、踏步、木地板；`EXT_LowerWalls` 保持可见；把 `EXT_UpperWalls_Roof` 的 MeshRenderer 在进屋时设为 `ShadowCastingMode.ShadowsOnly`，离开时恢复原模式。不要停用整个建筑。材质 `Mat_CutSection_Cap` 保持深炭灰、高粗糙、非金属。
- 根节点 BoxCollider 设置 `isTrigger=true`；`enterable_manifest.json` 每栋的 `interior_bounds.center / size` 都是 **Unity 建筑根本地米制**，不含屋檐、台阶与地基。`light_anchors` 同一坐标系；可直接在同名空节点添加灯光，不需要从 FBX 世界坐标再换轴。
- `INT_Door_Pivot` 已在左铰链，保留导入时的闭合局部四元数。绕自身 Y 正向打开：`door.localRotation = closedRotation * Quaternion.AngleAxis(angle, Vector3.up);`，`angle` 在 0–100 度。不要直接覆盖 `localEulerAngles.y` 或重新计算中心点。
- `COL_StairRamp` **只绑定静态非凸 MeshCollider，禁用它的 MeshRenderer**，不按一级一级的踏步叠加碰撞。可活动门扇用随门旋转的轻量碰撞体；墙体/室内地板按实际开口布置静态碰撞。不要为整个家具组、整栋建筑及屋顶自动生成凸包，否则会把走道或入口重新封住。
- 材质按清单中的材质名映射到 URP/Lit。复用原外立面烘焙图集和 UV；新增木、石、织物、铁件等共用纹理。Base Color/Emission 读 sRGB；Normal 作为法线贴图；Roughness 线性读取，URP 需要 Smoothness，做 `1 - roughness` 后写入 MetallicGloss 的 Alpha。不把 Roughness 直接当 Smoothness。

## 2.8 km 远景

`Vista_Surround_Mountains` 是空心单层壳，不是新的可玩 Terrain。模型已经在原始世界坐标中；与原地形共用同一坐标根、零平移、单位缩放，不要把 pivot 再移到地形中心。使用 `vista_surround_albedo.png`（sRGB、Clamp、mipmaps），不需要碰撞、NavMesh 或实时投影。

远山 FBX 不会覆盖工程雾效和裁切距离。现有探索相机的 800 m 远裁切面和 55–260 m 线性雾会遮掉千米外的山脊。希望保留村内雾时，可仅给远景材质使用独立的远距雾曲线，并让相机或专用远景相机的 far clip 覆盖整个壳（从村内观察建议约 2.5–3 km）；不要直接清掉全场景的雾。

## 复查

`qa_stage8.json` 是导出后二次读取 FBX 的实测结果。Blender 剖视预览使用打开的门和隐藏的屋顶；它不是 Unity 截图。最终还需在项目内用角色胶囊走一次门槛与台阶，确认相机、阴影及触发逻辑符合实际玩法。
