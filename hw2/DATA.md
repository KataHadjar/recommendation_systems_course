# Данные

Студент: Постнов Иван Сергеевич.

Источник: [архив датасета Дзена](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0).

Распаковать архив в корень проекта так, чтобы появились файлы:

- `zen_dataset/user_ratings.gz`
- `zen_dataset/item_meta.gz`


## Запуск

В активном окружении проекта установите CUDA-сборку PyTorch и остальные зависимости:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```
