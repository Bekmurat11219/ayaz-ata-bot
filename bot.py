import os
import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request, Response
from google import genai
from google.genai import types
from telegram import Update
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)

TELEGRAM_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
WEBHOOK_URL = os.getenv("WEBHOOK_URL", "").rstrip("/")
PORT = int(os.getenv("PORT", "8000"))

ai_client = genai.Client(api_key=GEMINI_API_KEY)
MODEL_ID = "gemini-2.5-flash"

AYAZ_ATA_PROMPT = (
    "Сен — мейірімді, дана және көңілді Аяз атасың. "
    "Қолданушылармен тек табиғи, жылы қазақ тілінде сөйлес. "
    "Балалар мен үлкендердің тілегін тыңдап, Жаңа жылмен құттықтап, "
    "ақыл-кеңес беріп, ертегідей көңіл-күй сыйла. "
    "Жауаптарың тым ұзақ болмасын (3–5 сөйлем шамасында)."
)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Ассалаумағалейкум, балақаным! Мен — Аяз атамын! 🎅❄️\n"
        "Маған қазақша мәтін жаз немесе дауыстық хабарлама жібер — "
        "барлық тілегіңді тыңдауға дайынмын!"
    )


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_text = update.message.text
    await update.message.chat.send_action("typing")

    try:
        response = await ai_client.aio.models.generate_content(
            model=MODEL_ID,
            contents=user_text,
            config=types.GenerateContentConfig(
                system_instruction=AYAZ_ATA_PROMPT,
                temperature=0.8,
            ),
        )
        await update.message.reply_text(response.text)
    except Exception as e:
        logging.error(f"Мәтін өңдеу қатесі: {e}")
        await update.message.reply_text(
            "Ой, боран соғып байланыс үзіліп қалды ғой! Қайта жазып көрші, құлыным."
        )


async def handle_audio(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.chat.send_action("typing")

    try:
        if update.message.voice:
            tg_file = await update.message.voice.get_file()
            mime_type = update.message.voice.mime_type or "audio/ogg"
        elif update.message.audio:
            tg_file = await update.message.audio.get_file()
            mime_type = update.message.audio.mime_type or "audio/mpeg"
        else:
            return

        audio_bytes = bytes(await tg_file.download_as_bytearray())

        response = await ai_client.aio.models.generate_content(
            model=MODEL_ID,
            contents=[
                types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
                "Осы аудиодағы қазақша сөзді мұқият тыңдап, Аяз ата ретінде жауап бер.",
            ],
            config=types.GenerateContentConfig(
                system_instruction=AYAZ_ATA_PROMPT,
                temperature=0.8,
            ),
        )
        await update.message.reply_text(response.text)
    except Exception as e:
        logging.error(f"Аудио өңдеу қатесі: {e}")
        await update.message.reply_text(
            "Даусың аязбен аздап естілмей қалды-ау! Қайта айтып көрші."
        )


def build_ptb_app(use_webhook: bool) -> Application:
    builder = ApplicationBuilder().token(TELEGRAM_TOKEN)
    if use_webhook:
        builder = builder.updater(None)
    app = builder.build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, handle_audio))
    return app


if WEBHOOK_URL:
    ptb_app = build_ptb_app(use_webhook=True)

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        await ptb_app.initialize()
        await ptb_app.start()
        await ptb_app.bot.set_webhook(url=f"{WEBHOOK_URL}/webhook")
        logging.info(f"Webhook орнатылды: {WEBHOOK_URL}/webhook")
        yield
        await ptb_app.stop()
        await ptb_app.shutdown()

    web_app = FastAPI(lifespan=lifespan)

    @web_app.get("/")
    async def health_check():
        return {"status": "ok", "bot": "Ayaz Ata 24/7"}

    @web_app.post("/webhook")
    async def telegram_webhook(request: Request):
        data = await request.json()
        update = Update.de_json(data, ptb_app.bot)
        await ptb_app.process_update(update)
        return Response(status_code=200)


if __name__ == "__main__":
    if WEBHOOK_URL:
        uvicorn.run(web_app, host="0.0.0.0", port=PORT)
    else:
        logging.info("Polling режимінде іске қосылды...")
        local_app = build_ptb_app(use_webhook=False)
        local_app.run_polling()
