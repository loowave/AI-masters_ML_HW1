# HW1. Предсказание стоимости подержанных автомобилей

[Ноутбук с экспериментами](HW1_Regression_review.ipynb)
[Результаты и оценка приложения](results.md)
[Приложение в streamlit community cloud](https://ai-mastersmlhw1-6vjrtkxa6fdw9pezggcutc.streamlit.app/)

## Локальный запуск

### Windows

В PowerShell из корня репозитория с обычным Windows CPython 3.12 x64:

```powershell
py -3.12 -m venv .venv-win
.\.venv-win\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv-win\Scripts\python.exe -m streamlit run app.py
```

### macOS и Linux

В терминале из корня репозитория с установленным Python 3.12:

```bash
python3.12 -m venv .venv-unix
./.venv-unix/bin/python -m pip install --only-binary=:all: -r requirements.txt
./.venv-unix/bin/python -m streamlit run app.py
```

Приложение откроется на [localhost:8501](http://localhost:8501).

## Приложение

Принимает формат CSV в UTF-8 с разделителем-запятой. Все десять столбцов обязательны, пустые ячейки заполнит модель.

```csv
year,km_driven,fuel,seller_type,transmission,owner,mileage,engine,max_power,seats
2014,75000,Diesel,Individual,Manual,First Owner,20 kmpl,1248 CC,74 bhp,5
```

