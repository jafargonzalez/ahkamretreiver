# سه پردۀ بازبینی (بدون تغییر در داده‌های تأییدشده)

فایل‌ها: `data/reports/review/` — CSVها `utf-8-sig` هستند (Excel).

## ۱. پرسش‌ها — `questions_review.csv`
- ردیف: **208** پرسش روی **52** مسأله، سبک‌ها: `{'simple': 52, 'colloquial': 52, 'scenario': 52, 'keyword': 52}`
- `validated=true`: **0** (هیچ پرسشی تأیید نشده است)
- ستون‌ها: شناسه، شمارۀ رسمی، عنوان و مسیر مسأله، متن کامل مسأله، سبک، متن پرسش، وضعیت اعتبارسنجی، model/timestamp، و دو ستون خالی `reviewer` / `review_note` برای علامت‌زدنِ شما.

## ۲. needs_review — `needs_review_*.csv`
- رکوردها: **923**؛ فقط‌یادداشت: **0**
- دستۀ ستون `verdict_bucket`: `A_no_verdict` = **267** · `B_verdict_ambiguous` = **69** · `C_verdict_ok_other_flag` = **587**
- بدون verdict: **267** · verdict مبهم: **69** (دو فهرست جدا: `needs_review_no_verdict.csv` و `needs_review_verdict_amb.csv`)
- شمارش کامل علل و ترکیبشان در `needs_review_report.txt`؛ هر ردیف «علت + متن مسأله + مقدار استخراج‌شده» (`extracted_verdicts` / `extracted_topics`) دارد.
- نبود verdict خطا حساب نشده و برای هیچ مسأله‌ای حکمی ساخته نشده است.

## ۳. استنادها — `citations_no_source.{csv,txt}`
- 7 از 27 استناد `source=null` دارند؛ هرکدام با متن کامل، شمارۀ مسأله، شناسه، xpath و **شمارۀ خط/ستون در XML**.
- رشته‌ای که در XML پیدا نشد: 0
- ستون `suggested_source` عمداً خالی است (هیچ منبعی حدس زده نشده).
