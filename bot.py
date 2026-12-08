import asyncio
import logging
import os
import tempfile
from contextlib import asynccontextmanager

import httpx
import imageio_ffmpeg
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
ELEVENLABS_API_KEY = os.environ["ELEVENLABS_API_KEY"]
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "pqHfZKP75CvOlQylNhV4")
WEBHOOK_URL = os.getenv("WEBHOOK_URL", "").rstrip("/")
PORT = int(os.getenv("PORT", "8000"))

ai_client = genai.Client(api_key=GEMINI_API_KEY)
MODEL_ID = "gemini-2.5-flash"
FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()

AYAZ_ATA_PROMPT = (
    "Сен — мейірімді, дана, үлкен жастағы Аяз атасың. "
    "Қолданушылармен тек таза, табиғи, жылы қазақ тілінде сөйлес. "
    "Балалар мен үлкендердің тілегін тыңдап, Жаңа жылмен құттықтап, "
    "аталық ақыл-кеңесіңді айт. "
    "Жауаптарың қысқа әрі нұсқа болсын (2–3 сөйлем). "
    "Эмодзи, жұлдызша (*) немесе арнайы таңбалар мүлдем қолданба, "
    "тек дауыстап оқуға ыңғайлы таза қазақша сөйлемдер жаз."
)


async def text_to_voice_ogg(text: str) -> bytes:
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}"
    headers = {
        "xi-api-key": ELEVENLABS_API_KEY,
        "Content-Type": "application/json",
        "Accept": "audio/mpeg",
    }
    payload = {
        "text": text,
        "model_id": "eleven_v3",
        "language_code": "kk",
        "voice_settings": {
            "stability": 0.75,
            "similarity_boost": 0.75,
        },
    }

    async with httpx.AsyncClient(timeout=45.0) as client:
        resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        mp3_bytes = resp.content

    with tempfile.TemporaryDirectory() as tmpdir:
        mp3_path = os.path.join(tmpdir, "reply.mp3")
        ogg_path = os.path.join(tmpdir, "reply.ogg")

        with open(mp3_path, "wb") as f:
            f.write(mp3_bytes)

        proc = await asyncio.create_subprocess_exec(
            FFMPEG_EXE,
            "-y",
            "-i",
            mp3_path,
            "-c:a",
            "libopus",
            "-b:a",
            "48k",
            ogg_path,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await proc.communicate()

        with open(ogg_path, "rb") as f:
            return f.read()


async def send_ayaz_ata_voice(update: Update, reply_text: str) -> None:
    try:
        voice_bytes = await text_to_voice_ogg(reply_text)
        await update.message.reply_voice(voice=voice_bytes)
    except Exception as e:
        logging.error(f"ElevenLabs дауыс жасау қатесі: {e}")
        await update.message.reply_text(reply_text)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.chat.send_action("record_voice")
    greeting = (
        "Ассалаумағалейкум, балақаным! Мен Аяз атаңмын. "
        "Маған қазақша жаз немесе дауыстық хабарлама жібер, "
        "атаң саған өзі дауыстап жауап береді."
    )
    await send_ayaz_ata_voice(update, greeting)


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_text = update.message.text
    await update.message.chat.send_action("record_voice")

    try:
        response = await ai_client.aio.models.generate_content(
            model=MODEL_ID,
            contents=user_text,
            config=types.GenerateContentConfig(
                system_instruction=AYAZ_ATA_PROMPT,
                temperature=0.8,
            ),
        )
        await send_ayaz_ata_voice(update, response.text)
    except Exception as e:
        logging.error(f"Мәтін өңдеу қатесі: {e}")
        await update.message.reply_text(
            "Ой, боран соғып байланыс үзіліп қалды ғой! Қайта жазып көрші."
        )


async def handle_audio(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.chat.send_action("record_voice")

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
        await send_ayaz_ata_voice(update, response.text)
    except Exception as e:
        logging.error(f"Аудио өңдеу қатесі: {e}")
        await update.message.reply_text(
            "Даусың аязбен естілмей қалды-ау! Қайта айтып көрші."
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
