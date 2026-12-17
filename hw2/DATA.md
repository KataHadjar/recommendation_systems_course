# Данные

Студент: Постнов Иван Сергеевич.

Источник: [архив датасета Дзена](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0).

Распакуйте архив в корень проекта так, чтобы появились файлы:

- `zen_dataset/user_ratings.gz`
- `zen_dataset/item_meta.gz`


## Запуск с GPU

В активном окружении проекта установите CUDA-сборку PyTorch и остальные зависимости:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Затем выберите это же окружение как kernel ноутбука и перезапустите kernel. Проверка `torch.cuda.is_available()` должна вернуть `True`; ноутбук также печатает имя GPU. Обычная CPU-сборка PyTorch не подойдёт: перед обучением LightGCN ноутбук остановится с понятной ошибкой, если CUDA недоступна, а раздел EDA можно запускать отдельно. В текущей конфигурации LightGCN использует GPU, TF-IDF, FAISS (`faiss-cpu`) и LightGBM работают на CPU.
