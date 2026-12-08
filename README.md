# Houdini Studio Render v2.0 (GPU + CPU)

![Houdini Studio Render Demo](preview/studio_render_demo.png)

Встроенный 3D PBR-рендерер с **аппаратным GPU-ускорением (OpenGL 3.3 Core)** и автоматическим CPU-фолбэком (`numpy` + `Pillow`), а также кнопка **Studio Render** для полки **SideFX Houdini 20.5**.  
Работает прямо внутри Houdini UI и `hython` без внешней лицензии Karma/Mantra и без установки сторонних `pip`-пакетов (использует встроенные в Houdini `PySide2` и `PyOpenGL`).

### ⚡ GPU OpenGL 3.3 vs CPU NumPy (бенчмарк на NVIDIA Quadro RTX 3000)

![GPU vs CPU Benchmark](preview/gpu_vs_cpu_benchmark.png)

*Сцена `Street Light + Cable` (15 747 полигонов, `1280×720` @ `2× SSAA` = `2560×1440`): **0.43 с на GPU** против **7.34 с на CPU** (**ускорение в 17× раза** при более чёткой карте теней `1536×1536` и совпадении картинки `PSNR = 43.8 dB`).*

### 💡 Поддержка родных источников света Houdini (`/obj`)

![Родные источники света Houdini](preview/native_lights_showcase.png)

*Слева: родной `hlight::2.0` (`Distant`) с тёплым закатным светом + `envlight`. Справа: ночная улица с 3 родными `Spot Light` + 1 неоновым `Point Light` — реальные конусы света, затухание и цветные блики за **0.43 с на GPU** (`PSNR = 46.2 dB` с CPU).*

### ✨ Аппаратный рендер частиц (POPs / FLIP / Points)

![Houdini Particles Showcase](preview/particles_showcase.png)

*Слева: 35 000 частиц в режиме **3D PBR-сферы** (аналитический ray-sphere impostor в OpenGL 3.3 Core — бесконечная гладкость без полигонов, реальные тени и SSAO; 100 000 частиц рендерятся за **0.49 с**). Справа: **Светящиеся искры (Glow)** с растяжкой по вектору скорости `v` и перекрытием 3D-геометрией за **0.15 с**.*

### 🔥 Аппаратный рендер объёмов — дым и огонь (Pyro / OpenVDB)

![Houdini Pyro Volumes Showcase](preview/volumes_showcase.png)

*GPU Volumetric Raymarching на 3D-текстуре (`GL_TEXTURE_3D` `GL_RG16F`): самозатенение клубов дыма (Beer–Lambert + multi-scatter), перекрытие с 3D-геометрией по Z-буферу и blackbody-огонь по полям `density` + `flame`/`heat`/`temperature` — всё вместе со светящимися искрами за **0.14–0.35 с** на Quadro RTX 3000.*

## Возможности
- **Аппаратное GPU-ускорение (`backend="auto" | "gpu" | "cpu"`)** — 5-проходный deferred PBR пайплайн на OpenGL 3.3 Core (Shadow Map `1536×1536` / `2048×2048` → MRT G-Buffer + Ray-Sphere частицы → полноэкранный PBR + PCF + SSAO + ACES → светящиеся искры → Volumetric Raymarching) с безопасным сохранением/восстановлением контекста Houdini и прозрачным откатом на CPU NumPy при отсутствии GPU.
- **Родные источники света Houdini (`lighting_mode="auto" | "scene" | "hybrid" | "studio"`)** — автоматически считывает до 16 активных нод света из `/obj` (включая вложенные `subnet`): `hlight::2.0` (`Point`, `Spot` с `coneangle`/`conedelta`, `Distant`, `Sun`, `Grid`/`Disk`/`Sphere` Area), `envlight` и `ambient` с учётом `light_color`, `light_intensity`, `light_exposure`, затухания (`atten_type`) и теней от главного света.
- **Выбор области рендера** — **«Вся видимая сцена (/obj)»** (по умолчанию на `/obj`, включая вложенные `subnet`) или **«Только выделенное»** (по умолчанию внутри SOP-сети).
- **Рендер из текущего Viewport** — автоматически считывает позицию, направление и FOV активной камеры вьюпорта (что видите на экране, то и рендерится) либо строит авто-орбиту 3/4 вокруг объекта.
- **Умный выбор геометрии** — рендерит выделенную SOP-ноду, выделенные OBJ-объекты (авто-сборка в мировых координатах) или всю видимую сцену `/obj` целиком.
- **4 пресета PBR-материалов**:
  - `cd_matte` — матовый PBR (архитектура, ландшафт, деревья);
  - `cd_plastic` — глянцевый пластик с clearcoat (LEGO, пропсы);
  - `gear_metal` — латунь/сталь с металлическими бликами (по `gear_id`/`gear_layer`);
  - `custom_pbr` — чтение примитивных атрибутов `Cd`, `pbr_rough`, `pbr_metal`, `pbr_coat`.
- **Студийное качество**: точный перспективный Z-буфер, мягкие 3×3 PCF-тени (Shadow Map), Screen-Space Ambient Occlusion (SSAO), 3-точечный свет, студийный пол с сеткой и затуханием к горизонту, ACES Filmic tone mapping и сглаживание 2× SSAA.
- **Аппаратный рендер объёмов (`volume_mode="auto" | "thick_smoke" | "fire" | "light_mist" | "off"`)** — GPU Volumetric Raymarching для Houdini Volume и OpenVDB (`density`, `flame`, `heat`, `temperature`) с самозатенением от главного света, внутренним свечением огня (blackbody) и точным перекрытием с полигонами и полом.
- **Аппаратный рендер частиц (`particle_style="sphere" | "glow" | "off"`, `particle_scale`)** — нативная поддержка точек **POPs / FLIP / Scatter** с чтением `pscale`, `Cd`, `Alpha` и `v`: аналитические 3D PBR-сферы с тенями и SSAO (100 000+ частиц за `0.49 с`) или светящиеся искры с растяжкой по вектору скорости `v` и корректным перекрытием геометрией.
- **Разрешения кадра вплоть до 4K (`3840×2160` UHD и `4096×2160` DCI)** — 11 готовых пресетов (`720p`, `README`, `HD+`, `Full HD`, `2K QHD`, `4K UHD`, `4K DCI`, `800×800`, `1080×1080`, `2048×2048`, `1080×1920 9:16`) с автоматическим повышением карты теней до `2048×2048` на 2K/4K и проверкой `GL_MAX_TEXTURE_SIZE`.
- **Инфо-плашка на рендере (`show_hud=True`)** — опциональная аккуратная полупрозрачная HUD-плашка в углу кадра: название файла, разрешение и движок (`GPU`/`CPU`), количество полигонов/треугольников, частиц и разрешение вокселей объёма, время рендера и имя `.hip`-сцены.
- **Конвертация линий (`Wire Radius`)** — опционально превращает кривые и рёбра в 3D-трубки заданного радиуса.
- **Генератор карточек-коллажей** — функция `compose_showcase_grid()` для автоматической сборки превью для README и презентаций.

## Установка в Houdini 20.5
1. Склонируйте репозиторий в удобную папку, например `C:/HoudiniTools/houdini-studio-render`.
2. Скопируйте иконку `config/Icons/studio_render.svg` в вашу пользовательскую папку Houdini:
   ```text
   <Документы>/houdini20.5/config/Icons/studio_render.svg
   ```
3. Скопируйте полку `toolbar/studio_render.shelf` в:
   ```text
   <Документы>/houdini20.5/toolbar/studio_render.shelf
   ```
   и укажите путь к папке репозитория в `script_dir` (или задайте переменную окружения `STUDIO_RENDER_DIR`).
4. Перезапустите Houdini 20.5 — на полке появится кнопка **Studio Render**.

## Использование из Python / `hython`
```python
import sys, hou
sys.path.insert(0, r"C:/path/to/houdini-studio-render")
import studio_render

node = hou.node("/obj/geo1/OUT")
studio_render.render_sop_studio(
    node,
    out_png="preview.png",
    res=(1280, 720),
    ssaa=2,
    cam_angles=(34.0, 24.0),
    material_mode="cd_matte",
    add_floor=True,
    floor_grid=True,
    backend="auto",          # "auto" (GPU -> CPU), "gpu" или "cpu"
    lighting_mode="auto",    # "auto" (родной свет /obj -> студия), "scene", "hybrid" или "studio"
    particle_style="sphere", # "sphere" (3D PBR-сферы), "glow" (искры по v) или "off"
    particle_scale=1.0,      # множитель размера частиц (pscale)
    volume_mode="auto",      # "auto", "thick_smoke", "fire", "light_mist" или "off"
    shadow_res=1536,         # разрешение карты теней (по умолчанию 1536 на GPU, 2048 на 2K/4K)
    show_hud=True,           # инфо-плашка (имя файла, полигоны/частицы/объём, время рендера)
)
```

## Структура репозитория
- `studio_render.py` — ядро 3D PBR-рендерера (маршрутизация GPU/CPU, извлечение полигонов/частиц/объёмов, HUD-плашка, `compose_showcase_grid()`).
- `studio_render_gpu.py` — аппаратный OpenGL 3.3 Core GPU-бэкенд (GLSL-шейдеры, MRT G-Buffer, PCF, SSAO, ACES, Ray-Sphere частицы, Glow-искры, 3D-текстурный Volumetric Raymarching).
- `shelf_studio_render.py` — Qt-диалог (`hutil.Qt` / `PySide2`) с выбором движка, освещения, разрешений до 4K, частиц, объёмов и HUD.
- `toolbar/studio_render.shelf` — готовый файл полки Houdini.
- `config/Icons/studio_render.svg` — векторная иконка инструмента.
- `preview/studio_render_demo.png` — демонстрация пресетов материалов.
- `preview/gpu_vs_cpu_benchmark.png` — сравнение скорости и качества GPU vs CPU.
- `preview/native_lights_showcase.png` — демонстрация родных источников света Houdini (`Distant`, `Spot`, `Point`, `Envlight`).
- `preview/particles_showcase.png` — демонстрация GPU-рендера частиц (3D PBR-сферы и светящиеся искры с растяжкой по `v`).
- `preview/volumes_showcase.png` — демонстрация GPU Volumetric Raymarching для Pyro/OpenVDB дыма и огненного взрыва.
