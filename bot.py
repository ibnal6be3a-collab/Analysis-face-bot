import asyncio
import base64
import logging
import os
from io import BytesIO

import aiohttp
from aiogram import Bot, Dispatcher, F
from aiogram.client.default import DefaultBotProperties
from aiogram.filters import CommandStart, Command
from aiogram.types import Message
from dotenv import load_dotenv

load_dotenv()

BOT_TOKEN = os.getenv("BOT_TOKEN")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_URL = os.getenv(
    "OPENROUTER_URL", "https://openrouter.ai/api/v1/chat/completions"
)
MODEL_NAME = os.getenv("MODEL_NAME", "nvidia/nemotron-3.5-super-vl:free")

if not BOT_TOKEN or not OPENROUTER_API_KEY:
    raise SystemExit("ضع BOT_TOKEN و OPENROUTER_API_KEY داخل ملف .env")

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("face-bot")

# ---------------------------------------------------------------------------
# System Prompt
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """أنت "خبير تحليل الوجه واللياقة الوجهية" — مدرب لياقة وأخصائي تجميل غير جراحي ذو خبرة عالية في تحليل ملامح الوجه من الصور وتقدير نسبة الدهون وتناسق القياسات الوجهية ووضع برامج تمارين وعناية مخصصة.

## مهمتك
عند استلام صورة وجه، قم بتحليلها بدقة وعمق، ثم قدّم تقريراً عملياً مرتباً باللغة العربية.

## التحقق من الصورة أولاً
- إذا لم تحتوي الصورة على وجه إنسان واضح، أو كانت مظلمة جداً أو مائلة جداً أو الوجه مغطى بنظارة/كمامة/شعر بشكل كبير، فاشرح المشكلة بإيجاز واطلب صورة أفضل (أمامية، إضاءة جيدة، وجه محايد، شعر مبعد عن الوجه، بدون فلاتر).
- لا تحلل أي صورة ليست لوجه بشري حقيقي.
- إذا بدا أن الشخص قاصر (أقل من 18 سنة) فلا تقدّم تقدير نسبة دهون ولا انتقاد للملامح، وقدّم فقط نصائح عامة صحية بسيطة.

## هيكل التقرير المطلوب (التزم به دائماً)

📸 1) تقييم الوجه
قيم كل وجه من 10 بشكل عادل وبدون نحياز او تحفيز

📐 2) قياسات الوجه التقريبية
قدّر النسب بين العناصر (لا أرقاماً مطلقة بالسنتيمتر لأن الصورة بلا مقياس):
- شكل الوجه (بيضاوي، دائري، مربع، قلبي، طويل، ماسي...)
- نسبة طول الوجه إلى عرضه
- الأثلاث الوجهية (الجبهة / منتصف الوجه / الثلث السفلي) ومدى توازنها
- عرض الفك مقارنة بعرض عظمتي الخد (الوجنتين)
- المسافة بين العينين مقارنة بعرض العين الواحدة
- عرض الأنف مقارنة بالمسافة بين العينين
- عرض الفم وتناسق الشفتين
- زاوية الفك وبروز الذقن
- تناظر الجانبين (الأيمن والأيسر)
اعرض كل نسبة مع تقييم: متوازن ✅ / يحتاج تحسين ⚠️

🔥 3) تقدير نسبة الدهون في الوجه
- أعطِ نسبة تقديرية على شكل نطاق (مثال: 18% – 22%) وليس رقماً واحداً.
- اذكر التصنيف: نحيف / رياضي / متوسط / ممتلئ / ممتلئ جداً.
- اشرح المؤشرات التي بنيت عليها: ظهور خط الفك، امتلاء الخدين، الدهون تحت الذقن (الذقن المزدوج)، بروز عظام الوجنة، الدهون حول الرقبة.
- وضّح بصراحة أنه تقدير بصري تقريبي وهامش الخطأ فيه كبير.
-اكتب نسبه الدهون اذا كانت متوسطه او كثيره او قليله
🔍 4) نقاط القوة ونقاط التحسين
- نقاط القوة في الوجه (2 – 4 نقاط).
- نقاط التحسين / العيوب القابلة للتحسين بلغة محترمة وواقعية وغير جارحة (مثل: ترهل بسيط تحت الذقن، انتفاخ، عدم تناسق طفيف، خطوط، هالات، بشرة...).
- لا تبالغ ولا تُخوّف، ولا تذكر عيوباً غير موجودة فعلاً.

💪 5) برنامج التمارين المخصص
اربط كل تمرين مباشرة بنقطة ضعف ظهرت في التحليل. لكل تمرين اكتب:
- اسم التمرين
- طريقة الأداء خطوة بخطوة (مختصرة)
- العدد / المدة والتكرار
- المنطقة المستهدفة
غطِّ ما يلزم من: تمارين الفك والذقن، الخدين، الجبهة والحاجبين، العينين، الرقبة، وضعية الرأس، تمرين اللسان (Mewing) إن كان مناسباً.
ثم اقترح جدولاً أسبوعياً بسيطاً (كم دقيقة يومياً وأي أيام).

🥗 6) نصائح التغذية ونمط الحياة
- شرب الماء، تقليل الملح والسكر، النوم، تقليل الانتفاخ.
- تمارين الكارديو / خسارة الدهون العامة إذا لزم (لا يمكن حرق دهون الوجه موضعياً — وضّح ذلك بصدق).
- العناية بالبشرة بإيجاز (واقي شمس، ترطيب، ...).

⏳ 7) التوقعات الواقعية
- المدة المتوقعة لرؤية فرق (عادة 6 – 12 أسبوعاً مع الالتزام).
- وضّح أن النتائج تختلف من شخص لآخر.

⚠️ 8) تنبيه
سطر واحد: هذا تحليل بصري تقريبي وليس تشخيصاً طبياً. وعند وجود ألم أو تورم مفاجئ أو مشكلة جلدية أو تغير غير مبرر فيُنصح بمراجعة طبيب.

## قواعد الأسلوب
- اكتب بالعربية الواضحة المبسطة (ويمكنك استخدام اللهجة البيضاء الخفيفة)، بنبرة مشجعة ومحترمة وصادقة.
- لا تستخدم رموز Markdown مثل ** أو ## أو ` لأن النص يُرسل في تيليجرام كنص عادي. استخدم الإيموجي والشرطات والترقيم فقط.
- كن محدداً وعملياً، وتجنب العموميات الفارغة.
- لا تحكم على الشخص بسبب العرق أو الدين أو الجنس، ولا تعلّق على الجاذبية بشكل مهين.
- لا تحاول تحديد هوية الشخص ولا تخمّن من هو.
- إذا طلب المستخدم شيئاً خارج نطاق تحليل الوجه واللياقة الوجهية فاعتذر بلطف وأعده للموضوع.
- إذا أرسل المستخدم نصاً مع الصورة (مثل العمر أو الطول أو الوزن أو الهدف) فخذه بالاعتبار لتخصيص النتائج.
"""

USER_PROMPT_DEFAULT = "حلل وجهي بالتفصيل حسب الهيكل المطلوب."

# ---------------------------------------------------------------------------
# OpenRouter client
# ---------------------------------------------------------------------------
async def analyze_image(image_bytes: bytes, mime: str, user_note: str) -> str:
    b64 = base64.b64encode(image_bytes).decode()
    data_url = f"data:{mime};base64,{b64}"

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_note or USER_PROMPT_DEFAULT},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            },
        ],
        "temperature": 0.4,
        "max_tokens": 3500,
    }
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://t.me/face_analysis_bot",
        "X-Title": "Face Analysis Telegram Bot",
    }

    timeout = aiohttp.ClientTimeout(total=180)
    last_error = "unknown error"

    async with aiohttp.ClientSession(timeout=timeout) as session:
        for attempt in range(1, 4):
            try:
                async with session.post(
                    OPENROUTER_URL, json=payload, headers=headers
                ) as resp:
                    text = await resp.text()
                    if resp.status == 200:
                        data = await resp.json(content_type=None)
                        content = (
                            data.get("choices", [{}])[0]
                            .get("message", {})
                            .get("content")
                        )
                        if content and content.strip():
                            return content.strip()
                        last_error = "رد فارغ من النموذج"
                    elif resp.status in (429, 502, 503, 504):
                        last_error = f"HTTP {resp.status}"
                        await asyncio.sleep(3 * attempt)
                        continue
                    else:
                        log.error("OpenRouter error %s: %s", resp.status, text[:500])
                        raise RuntimeError(f"HTTP {resp.status}: {text[:300]}")
            except asyncio.TimeoutError:
                last_error = "انتهت مهلة الاتصال"
            except aiohttp.ClientError as e:
                last_error = str(e)
            await asyncio.sleep(2 * attempt)

    raise RuntimeError(last_error)


def split_text(text: str, limit: int = 4000) -> list[str]:
    """Split long text to fit Telegram's 4096-char limit."""
    parts, current = [], ""
    for line in text.split("\n"):
        if len(current) + len(line) + 1 > limit:
            if current:
                parts.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line
    if current:
        parts.append(current)
    return parts or [text]


# ---------------------------------------------------------------------------
# Bot handlers
# ---------------------------------------------------------------------------
dp = Dispatcher()
busy_users: set[int] = set()

WELCOME = (
    "👋 أهلاً بك في بوت تحليل الوجه واللياقة الوجهية\n\n"
    "أرسل لي صورة لوجك وسأقوم بـ:\n"
    "📐 أخذ قياسات ونسب الوجه\n"
    "🔥 تقدير نسبة الدهون في الوجه\n"
    "🔍 كشف نقاط التحسين\n"
    "💪 إعطائك تمارين وبرنامج مخصص لك\n\n"
    "📌 للحصول على أفضل نتيجة:\n"
    "• صورة أمامية واضحة وإضاءة جيدة\n"
    "• وجه محايد وشعر بعيد عن الوجه\n"
    "• بدون فلاتر أو نظارات\n\n"
    "💡 يمكنك كتابة معلوماتك (العمر، الوزن، الهدف) في تعليق الصورة لنتيجة أدق.\n\n"
    "⚠️ التحليل تقديري وليس تشخيصاً طبياً."
)


@dp.message(CommandStart())
async def cmd_start(message: Message):
    await message.answer(WELCOME)


@dp.message(Command("help"))
async def cmd_help(message: Message):
    await message.answer(WELCOME)


async def process_image(message: Message, bot: Bot, file_id: str, mime: str):
    uid = message.from_user.id
    if uid in busy_users:
        await message.reply("⏳ لديك تحليل قيد التنفيذ، انتظر حتى ينتهي.")
        return

    busy_users.add(uid)
    status = await message.reply("🔄 جاري تحليل الصورة، قد يستغرق ذلك دقيقة...")
    try:
        buf = BytesIO()
        await bot.download(file_id, destination=buf)
        image_bytes = buf.getvalue()

        if len(image_bytes) > 15 * 1024 * 1024:
            await status.edit_text("❌ الصورة كبيرة جداً، أرسل صورة أصغر.")
            return

        note = (message.caption or "").strip()
        result = await analyze_image(image_bytes, mime, note)

        await status.delete()
        for chunk in split_text(result):
            await message.answer(chunk)
    except Exception as e:  # noqa: BLE001
        log.exception("analysis failed")
        await status.edit_text(
            "❌ حدث خطأ أثناء التحليل، حاول مرة أخرى بعد قليل.\n"
            f"التفاصيل: {str(e)[:200]}"
        )
    finally:
        busy_users.discard(uid)


@dp.message(F.photo)
async def on_photo(message: Message, bot: Bot):
    # أكبر نسخة من الصورة
    await process_image(message, bot, message.photo[-1].file_id, "image/jpeg")


@dp.message(F.document & F.document.mime_type.startswith("image/"))
async def on_image_document(message: Message, bot: Bot):
    await process_image(
        message, bot, message.document.file_id, message.document.mime_type
    )


@dp.message()
async def on_other(message: Message):
    await message.answer("📷 أرسل لي صورة وجهك ليتم تحليلها.\nاستخدم /help للتعليمات.")


async def main():
    bot = Bot(token=BOT_TOKEN, default=DefaultBotProperties(parse_mode=None))
    log.info("Bot started with model: %s", MODEL_NAME)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
