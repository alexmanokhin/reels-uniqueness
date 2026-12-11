# reels-uniqueness

Скилл для Claude Code: находит, почему пробные рилсы (trial reels) в Instagram получают 0-20 просмотров из-за метки
повтора, и помогает сделать ролики серии непохожими друг на друга для алгоритма.

Instagram пишет на таких роликах: «Your trial reel won't get much reach because it looks like something you shared
before». У нас месяц без показов оставался почти каждый второй пробный рилс: 53 из 115. После исправления 2 из 52.
Полный разбор с цифрами: [hivibe.dev/shadowban](https://hivibe.dev/shadowban?utm_source=github).

## Что умеет

- **Измерить ролик до публикации.** Сравнивает его с прошлыми постами аккаунта открытой моделью Meta
  [SSCD](https://github.com/facebookresearch/sscd-copy-detection) и говорит: повтор, на грани или чисто. Один ролик
  на обычном компьютере занимает около 20 секунд.
- **Проверить всю историю аккаунта.** Показывает, какие посты выглядели для модели копиями прежних.
- **Сравнить два файла.** Видно, помогла ли правка: исходник против изменённой версии.
- **Подсказать, что менять.** Что не работает (титры, обрезка, оттенок, зерно, свет) и что работает (фон, план,
  сторона камеры), с нашими числами.
- **Поставить на поток.** Проверка перед каждой публикацией и ротация «декорация + план + сторона камеры» для серии.

## Установка

Нужны Claude Code, Python 3 и ffmpeg.

```bash
git clone https://github.com/alexmanokhin/reels-uniqueness ~/.claude/skills/reels-uniqueness
bash ~/.claude/skills/reels-uniqueness/scripts/setup.sh
```

`setup.sh` создаёт окружение внутри папки скилла, ставит numpy и torch и скачивает модель `sscd_disc_mixup`
(около 95 МБ) по ссылке проекта SSCD. Сама модель в этот репозиторий не входит.

## Как пользоваться

Открой Claude Code и напиши своими словами, например:

- «Мои пробные рилсы перестали показывать. Прошлые ролики лежат в папке ~/reels/published, новый в ~/reels/new.mp4.
  Проверь, не считает ли Instagram его повтором».
- «Проверь всю историю аккаунта: какие ролики выглядят копиями».
- «Я поменял фон и план. Сравни old.mp4 и new.mp4».
- «Собери мне проверку перед публикацией и ротацию декораций для серии».

Скрипты работают и без Claude:

```bash
cd ~/.claude/skills/reels-uniqueness
.venv/bin/python scripts/dupcheck.py add ~/reels/published --account myaccount   # история аккаунта
.venv/bin/python scripts/dupcheck.py check ~/reels/new.mp4 --account myaccount   # новый ролик против истории
.venv/bin/python scripts/dupcheck.py pair old.mp4 new.mp4                        # два файла друг с другом
.venv/bin/python scripts/dupcheck.py audit --account myaccount                   # каждый пост против постов до него
```

Пример ответа `check`:

```
frames 53 · history 445 posts
mean best match 0.43 · frames at 0.75+ 0% · frames at 0.90+ 0%
OK: does not look like a repeat of the account's earlier posts
```

Как читать: 80 % кадров на 0,90 и выше значит «не публиковать» (код выхода 3); 50 % кадров на 0,75 и выше значит
«на грани»; средние 0,45-0,69 без кадров выше 0,90 значит «чисто». Откуда эти пороги:
[references/findings.md](references/findings.md).

## Коротко о методе

1. Причина в самом ролике, а не в расписании: частота, время и паузы у нас на показы не влияли.
2. Модель сравнивает кадр целиком и обучена не замечать мелкие правки. Обрезка, оттенок, зерно, чистка метаданных,
   другой свет, другие титры не помогают: совпадение остаётся 0,81-0,95.
3. Помогает то, что меняет кадр целиком: другая декорация при плане по пояс, камера с другой стороны героя, другой
   план. Совпадение падает до 0,40-0,65.
4. Тот же файл второй раз пробным рилсом заливать нельзя: у нас не показан 4 раза из 4.
5. Мерить надо целый ролик, а не стоп-кадры.

## Границы

Это наш опыт на двух аккаунтах с 3D-мультиками, цифры на 10.12.2026. Настоящую модель и порог Instagram не
раскрывает; открытая модель Meta даёт хорошее приближение, но не гарантию. Проверка снимает одну причину нулевых
просмотров, а не все.

## Откуда ролики

Мультики, на которых всё это измерено, мы собираем кодом в Claude Code. Как сделать такие же:
[Сетап мультиков с 28 готовыми стилями](https://t.me/letsvibecode_bot?start=setup-gh_uniq). Блог автора:
[@failblog](https://t.me/failblog).

---

## In English

A Claude Code skill that finds out why Instagram trial reels get 0-20 views because of the repeat flag («looks like
something you shared before») and helps keep a video series visually unique. It measures a video against the account's
earlier posts with Meta's public copy-detection model SSCD (`scripts/dupcheck.py`), explains which changes move the
number (set, framing, camera side) and which do not (captions, crop, tint, grain, lighting), and sets up a pre-publish
check and a look rotation (`scripts/rotation.py`). Install: clone into `~/.claude/skills/reels-uniqueness`, run
`scripts/setup.sh`, then ask Claude Code about your reels. The skill text is in Russian; the scripts print English.
Numbers come from our own two accounts and are not Instagram documentation.

## License

MIT, see [LICENSE](LICENSE). The SSCD model belongs to Meta and is downloaded from the SSCD project under its own
MIT license.
