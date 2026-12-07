# Houdini Studio Render

![Houdini Studio Render Demo](preview/studio_render_demo.png)

Встроенный софтовый 3D PBR-рендерер на базе `numpy` + `Pillow` и кнопка **Studio Render** для полки **SideFX Houdini 20.5**.  
Работает прямо внутри Houdini UI и `hython` без внешней лицензии Karma/Mantra.

## Возможности
- **Рендер из текущего Viewport** — автоматически считывает позицию, направление и FOV активной камеры вьюпорта (что видите на экране, то и рендерится) либо строит авто-орбиту 3/4 вокруг объекта.
- **Умный выбор геометрии** — рендерит выделенную SOP-ноду, выделенные OBJ-объекты (авто-сборка в мировых координатах) или всю видимую сцену `/obj` целиком.
- **4 пресета PBR-материалов**:
  - `cd_matte` — матовый PBR (архитектура, ландшафт, деревья);
  - `cd_plastic` — глянцевый пластик с clearcoat (LEGO, пропсы);
  - `gear_metal` — латунь/сталь с металлическими бликами (по `gear_id`/`gear_layer`);
  - `custom_pbr` — чтение примитивных атрибутов `Cd`, `pbr_rough`, `pbr_metal`, `pbr_coat`.
- **Студийное качество**: точный перспективный Z-буфер, мягкие 3×3 PCF-тени (Shadow Map), Screen-Space Ambient Occlusion (SSAO), 3-точечный свет, студийный пол с сеткой и затуханием к горизонту, ACES Filmic tone mapping и сглаживание 2× SSAA.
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
)
```

## Структура репозитория
- `studio_render.py` — ядро 3D PBR-рендерера и генератор коллажей `compose_showcase_grid()`.
- `shelf_studio_render.py` — Qt-диалог (`hutil.Qt` / `PySide2`) и логика кнопки для полки Houdini.
- `toolbar/studio_render.shelf` — готовый файл полки Houdini.
- `config/Icons/studio_render.svg` — векторная иконка инструмента.
- `preview/studio_render_demo.png` — демонстрация пресетов материалов.
