# Лабораторная работа № 5

## Операции с группами процессов и коммуникаторами. Двумерная декомпозиция матрицы

| Студент | Группа | Дисциплина |
|---|---|---|
| Душин Александр Владимирович | ПИН-м-о-26-1 | Параллельные вычисления |

Умножение матрицы на вектор с разбиением матрицы на блоки по сетке процессов $q \times q$ (коммуникаторы
строк и столбцов через `Split`, рассылка блоков через временные коммуникаторы `Range_incl` + `Create`),
метод сопряжённых градиентов на этой сетке и сравнение с одномерными версиями из ЛР3.
Отчёт: [report.md](report.md).

## Установка

Windows (MPI ставится в виртуальное окружение пакетом Intel MPI `impi-rt` из `requirements-dev.txt`):

```bat
py -3.13 -m venv .venv
.venv\Scripts\pip install -r requirements.txt -r requirements-dev.txt
set PATH=%CD%\.venv\Library\bin;%CD%\.venv\Scripts;%PATH%
```

В PowerShell последняя строка выглядит так:

```powershell
$env:PATH = "$PWD\.venv\Library\bin;$PWD\.venv\Scripts;$env:PATH"
```

Linux / WSL2:

```bash
sudo apt install openmpi-bin libopenmpi-dev
python3 -m pip install -r requirements.txt -r requirements-dev.txt
```

## Запуск

Команды выполняются из каталога `lab5/`. Число процессов — полный квадрат (1, 4, 9, 16, …);
при другом числе программа печатает ошибку и завершается.

### Часть 1: $b = A x$

```bash
mpiexec -n 4 python src/mat_vec_2d.py
mpiexec -n 9 python src/mat_vec_2d.py --data-dir data/uneven_7x5
```

По умолчанию — пример из методички (матрица 5×3) из `data/matvec`. Программа сверяет ответ с `numpy.dot`,
печатает `Check with numpy.dot: OK` и пишет результат в `Results_parallel.dat` (другое имя — `--output`).

### Часть 2: метод сопряжённых градиентов

```bash
mpiexec -n 4 python src/cg_2d.py
mpiexec -n 16 python src/cg_2d.py --tol 1e-8
mpiexec -n 9 python src/cg_2d.py --data-dir data/uneven_7x5
```

По умолчанию — система 1000×500 из ЛР3 (`data/cg`). Программа сверяет ответ с `numpy.linalg.lstsq`
и печатает время цикла метода (отдельно — время обменов). Параметры: `--tol` — ранняя остановка
при $\lVert r \rVert < tol \cdot \lVert r_0 \rVert$, `--maxiter` — наибольшее число итераций (по умолчанию $N$),
`--output` — файл для решения (по умолчанию `Results_cg_2d.dat`).

| Каталог | Размер | Файлы | Зачем |
|---|---|---|---|
| `data/matvec` | 5×3 | `xData.dat` | пример из методички для части 1 |
| `data/cg` | 1000×500 | `bData.dat` | система из ЛР3 для части 2 |
| `data/uneven_7x5` | 7×5 | `xData.dat`, `bData.dat` | неравномерные блоки; при 16 процессах часть блоков пустые |

Формат: `in.dat` — `N`, затем `M`; `AData.dat` — $M \cdot N$ чисел по строкам матрицы; `xData.dat` — $N$ чисел;
`bData.dat` — $M$ чисел. Новый набор (оба вектора сразу):

```bash
python scripts/generate_data.py --M 400 --N 300 --out data/custom
mpiexec -n 9 python src/cg_2d.py --data-dir data/custom
```

### Проверка

```bash
mpiexec -n 4 python scripts/check.py
mpiexec -n 9 python scripts/check.py 400 300
mpiexec -n 16 python scripts/check.py 7 5
```

`check.py` сверяет с `numpy` рассылку блоков, $A x$ и все три версии метода сопряжённых градиентов
на сгенерированной системе (по умолчанию 3000×200).

## Замеры (часть 3)

```bash
python scripts/benchmark.py
python scripts/analyze.py
```

`benchmark.py` (около 25 минут; на время замеров лучше закрыть тяжёлые программы) запускает `mpiexec`
на 1, 4, 9, 16 процессах и пишет сырые результаты в `report/raw/*.json`; отдельные эксперименты:
`python scripts/benchmark.py strong` или `shapes`. `analyze.py` строит графики `report/*.png` и таблицы
`report/*.csv`. Если `mpiexec` нет в `PATH`, путь к нему задаётся переменной `MPIEXEC`, список процессов —
переменной `LAB5_PROCS`.

## Проверки кода

```bash
flake8 src/ scripts/ --max-line-length=120 && black --check src/ scripts/ && mypy src/ scripts/ --ignore-missing-imports
```
