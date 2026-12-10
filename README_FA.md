# شبیه‌سازی اولیه Semantic-Aware RAG Consistency — نسخه 0.1

## هدف این نسخه
این نسخه فقط چهار سیاست پایه Milvus را در یک مدل انتزاعی مقایسه می‌کند:
`Strong`, `Bounded`, `Session`, `Eventually`.
در این نسخه هنوز Rule Engine، LinUCB، RAG واقعی، Embedding، و اتصال به Milvus وجود ندارد.

## هشدار روش‌شناختی
این شبیه‌ساز **مدل مفهومی و پارامتری** است؛ شبیه‌ساز داخلی Milvus نیست. مقادیر تأخیر و تازگی با توزیع‌های مصنوعی ساخته می‌شوند و نباید به‌عنوان نتیجه تجربی Milvus یا نتیجه مقاله گزارش شوند. هدف نسخه 0.1 بررسی صحت منطق اولیه و آماده‌کردن پایه تست است. پارامترها در مراحل بعد با اندازه‌گیری واقعی کالیبره می‌شوند.

## پیش‌نیاز
- Python 3.10 یا بالاتر
- در این نسخه هیچ کتابخانه خارجی لازم نیست.

## اجرا در Windows PowerShell
از پوشه پروژه، این دستورات را اجرا کن:

```powershell
python --version
python -m unittest discover -s tests -v
python simulation.py --queries 1000 --update-intensity 0.5 --bounded-staleness-ms 40 --seed 42
```

برای ذخیره نتایج در مسیر دیگر:

```powershell
python simulation.py --queries 1000 --update-intensity 0.5 --bounded-staleness-ms 40 --seed 42 --output-dir results
```

## خروجی‌ها
- `results/baseline_details.csv`: نتیجه تک‌تک Queryها برای هر سیاست.
- `results/baseline_summary.csv`: خلاصه Average/P95/P99 Latency، میزان Staleness و نرخ نقض بودجه تازگی.

## تفسیر پارامترها
- `update_intensity`: شدت مصنوعی تغییر اسناد، بین صفر و یک.
- `bounded_staleness_ms`: بودجه تازگی در **مدل شبیه‌سازی**؛ این مقدار هنوز ادعایی درباره پارامتر داخلی Milvus نیست.
- `freshness_budgets_ms`: بودجه تازگی اولیه برای کلاس‌های C0 تا C3؛ در نسخه‌های بعدی باید براساس semantics و آزمایش‌ها بازنگری شود.

## Milvus version target
هدف فعلی پیاده‌سازی واقعی، Milvus Server 3.0.7 و PyMilvus 3.0.4 است. نسخه‌ها در `config.json` ثبت شده‌اند تا آزمایش قابل تکرار باشد. این نسخه شبیه‌ساز هنوز به سرور Milvus وصل نمی‌شود.
