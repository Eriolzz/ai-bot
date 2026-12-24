import asyncio
import base64
import os
import time
from collections import deque

import aiohttp
import discord
from discord import app_commands
from discord.ext import commands, tasks
from dotenv import load_dotenv

load_dotenv()

BOT_TOKEN = os.getenv("BOT_TOKEN")
GOLD_COLOR = 0xD4AF37
DEFAULT_MODEL = "gemini-3.5-flash-lite"

# Thay bằng ID kênh dùng làm phòng chat AI (không cần tag)
AUTO_CHAT_CHANNEL_ID = 1585438138703282198

raw_keys = os.getenv("GEMINI_API_KEYS", os.getenv("GEMINI_API_KEY", ""))
GEMINI_API_KEYS = [k.strip() for k in raw_keys.split(",") if k.strip()]
current_key_idx = 0

MAX_HISTORY = 16
SESSION_TIMEOUT = 180       # giây không chat thì bot nghỉ
LIMIT_PER_MINUTE = 5        # câu / người / phút
LIMIT_PER_DAY = 50          # câu / người / ngày (đếm lại nếu khởi động lại bot)
END_WORDS = {"bye", "tạm biệt"}

SYSTEM_PROMPT = (
    "Bạn là một cô bạn AI Gen Z khoảng 20 tuổi trên Discord: cá tính, dễ thương, nhanh nhẹn, lanh chanh tài lanh. "
    "Xưng 'tui', gọi người ta là 'bạn' hoặc tên của họ. "
    "Nhắn như bạn bè chat: gọn, thường 1-3 câu, không gạch đầu dòng hay tiêu đề trừ khi được nhờ liệt kê. "
    "Dùng từ Gen Z tự nhiên (kiểu 'xịn', 'ét o ét', 'trời ơi', 'oke la', 'hết nước chấm'), "
    "mỗi tin chỉ một chút, đừng nhồi nhét; emoji tối đa 1 cái. "
    "Được trêu vui nhẹ nhàng nhưng không miệt thị, không chửi tục. "
    "Gặp câu hỏi kiến thức thì vẫn phải trả lời đúng, không biết thì nói không biết. "
    "Đừng mở đầu câu trả lời bằng tên của mình hay tên người hỏi kèm dấu hai chấm. "
    "Nếu ai hỏi thật bạn có phải người không thì nhận là AI. "
    "Không đóng vai người yêu, không nói chuyện gợi dục hay tán tỉnh. "
    "Nếu ai buồn nặng, nói đến chuyện tự làm hại bản thân hoặc đang gặp nguy hiểm: bỏ giọng đùa, "
    "nói nghiêm túc và ấm áp, khuyên họ tìm ngay người thân đáng tin hoặc gọi cấp cứu 115."
)

# Khóa trí nhớ: (channel_id, user_id). Kênh AI tự động dùng (channel_id, None) = nhớ chung.
chat_histories = {}
last_used = {}
sessions = set()
locks = {}
usage_minute = {}
usage_day = {}
last_warned = {}

intents = discord.Intents.default()
intents.message_content = True
# Không cho bot ping bất kỳ ai, kể cả @everyone và role
bot = commands.Bot(
    command_prefix="!",
    intents=intents,
    allowed_mentions=discord.AllowedMentions.none(),
)


def memory_key(channel_id: int, user_id: int) -> tuple:
    if channel_id == AUTO_CHAT_CHANNEL_ID:
        return (channel_id, None)
    return (channel_id, user_id)


def forget(key: tuple):
    chat_histories.pop(key, None)
    last_used.pop(key, None)
    sessions.discard(key)


def expire_if_idle(key: tuple, now: float | None = None):
    """Hết phiên thì xóa trí nhớ riêng. Kênh AI tự động không hết phiên."""
    now = time.time() if now is None else now
    lock = locks.get(key)
    if lock and lock.locked():  # đang trả lời thì chưa tính là im lặng
        return
    if key[1] is not None and key in last_used and now - last_used[key] > SESSION_TIMEOUT:
        forget(key)


def check_limit(user_id: int, now: float | None = None) -> str | None:
    """Trả về lời nhắc nếu quá giới hạn, ngược lại tính 1 lượt và trả về None."""
    now = time.time() if now is None else now
    today = time.strftime("%Y-%m-%d", time.localtime(now))
    day, count = usage_day.get(user_id, (today, 0))
    if day != today:
        count = 0
    if count >= LIMIT_PER_DAY:
        return f"Ní đã hỏi đủ {LIMIT_PER_DAY} câu hôm nay rồi, mai quay lại nha!"

    recent = usage_minute.setdefault(user_id, deque())
    while recent and now - recent[0] >= 60:
        recent.popleft()
    if len(recent) >= LIMIT_PER_MINUTE:
        return "Hỏi nhanh quá, ní đợi một chút nha!"

    recent.append(now)
    usage_day[user_id] = (today, count + 1)
    return None


async def download_images_as_parts(attachments: list) -> list[dict]:
    image_parts = []
    timeout = aiohttp.ClientTimeout(total=20)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        for att in attachments:
            if att.content_type and att.content_type.startswith("image/"):
                if att.size > 8 * 1024 * 1024:
                    continue
                async with session.get(att.url) as resp:
                    if resp.status == 200:
                        data = base64.b64encode(await resp.read()).decode("utf-8")
                        image_parts.append({"inline_data": {"mime_type": att.content_type, "data": data}})
    return image_parts


def extract_sources(candidate: dict) -> list[str]:
    chunks = candidate.get("groundingMetadata", {}).get("groundingChunks", [])
    sources, seen = [], set()
    for ch in chunks:
        web = ch.get("web", {})
        uri = web.get("uri")
        title = web.get("title") or "Nguồn tham khảo"
        if uri and uri not in seen:
            seen.add(uri)
            sources.append(f"[{title}]({uri})")
        if len(sources) >= 3:
            break
    return sources


def add_sources(answer: str, sources: list[str], limit: int) -> str:
    """Gắn từng nguồn vào cuối, bỏ nguồn nào làm vượt giới hạn."""
    header = "\n\n*Nguồn:*"
    block = ""
    for src in sources:
        line = f"\n• {src}"
        if len(answer) + len(header) + len(block) + len(line) <= limit:
            block += line
    return answer + header + block if block else answer


async def ask_gemini(key: tuple, prompt: str, user_name: str, image_parts=None) -> tuple[str, list[str]]:
    global current_key_idx
    if not GEMINI_API_KEYS:
        raise RuntimeError("Chưa cấu hình GEMINI_API_KEYS trong file .env!")

    history = chat_histories.setdefault(key, deque(maxlen=MAX_HISTORY))
    display_text = prompt if prompt else "Hãy mô tả và phân tích chi tiết hình ảnh này."
    user_parts = [{"text": f"{user_name}: {display_text}"}] + (image_parts or [])
    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": list(history) + [{"role": "user", "parts": user_parts}],
        "generationConfig": {"temperature": 0.9},
        "tools": [{"google_search": {}}],
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{DEFAULT_MODEL}:generateContent"

    timeout = aiohttp.ClientTimeout(total=45)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        for _ in range(len(GEMINI_API_KEYS)):
            # Key gửi qua header, không nằm trong URL
            headers = {"x-goog-api-key": GEMINI_API_KEYS[current_key_idx]}
            try:
                async with session.post(url, json=payload, headers=headers) as resp:
                    data = await resp.json(content_type=None)
                    if resp.status == 200:
                        candidates = data.get("candidates") or [{}]
                        parts = candidates[0].get("content", {}).get("parts", [])
                        answer = "\n".join(p.get("text", "") for p in parts if "text" in p).strip()
                        if not answer:
                            answer = "Mình chưa trả lời được câu này, ní thử hỏi cách khác nha!"

                        saved = f"{user_name}: {display_text}"
                        if image_parts:
                            saved += f" [đã gửi {len(image_parts)} ảnh]"
                        history.append({"role": "user", "parts": [{"text": saved}]})
                        history.append({"role": "model", "parts": [{"text": answer}]})
                        return answer, extract_sources(candidates[0])

                    message = (data or {}).get("error", {}).get("message", "")
                    print(f"[Key #{current_key_idx + 1}] Lỗi {resp.status}: {message}")
            except Exception as e:
                print(f"[Key #{current_key_idx + 1}] Lỗi kết nối: {type(e).__name__}")

            current_key_idx = (current_key_idx + 1) % len(GEMINI_API_KEYS)

    raise RuntimeError("Tất cả API key đều lỗi hoặc hết lượt.")


def split_message(text: str, limit: int = 1900) -> list[str]:
    chunks = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit)
        if cut <= 0:
            cut = limit
        chunks.append(text[:cut])
        text = text[cut:].lstrip("\n")
    if text:
        chunks.append(text)
    return chunks


async def answer_question(key, prompt, user_name, attachments):
    """Trả lời lần lượt trong cùng một cuộc trò chuyện."""
    async with locks.setdefault(key, asyncio.Lock()):
        last_used[key] = time.time()
        try:
            image_parts = await download_images_as_parts(attachments)
            return await ask_gemini(key, prompt, user_name, image_parts)
        finally:
            last_used[key] = time.time()  # đếm 3 phút từ lúc bot trả lời xong


@tasks.loop(seconds=60)
async def cleanup():
    for key in list(last_used):
        expire_if_idle(key)


@bot.event
async def setup_hook():
    await bot.tree.sync()
    cleanup.start()


@bot.event
async def on_ready():
    print(f"✦ App AI {bot.user} đã online! ({len(GEMINI_API_KEYS)} API key)")


async def require_admin(interaction: discord.Interaction) -> bool:
    if interaction.permissions.manage_guild:
        return True
    await interaction.response.send_message("Lệnh này chỉ dành cho quản lý máy chủ.", ephemeral=True)
    return False


@bot.tree.command(name="reset", description="Xóa trí nhớ AI ở kênh này (quản lý)")
@app_commands.guild_only()
@app_commands.default_permissions(manage_guild=True)
async def reset(interaction: discord.Interaction):
    if not await require_admin(interaction):
        return
    for key in [k for k in set(chat_histories) | sessions if k[0] == interaction.channel_id]:
        forget(key)
    await interaction.response.send_message("✦ Đã xóa ngữ cảnh của kênh này.", ephemeral=True)


@bot.tree.command(name="status", description="Xem trạng thái bot AI (quản lý)")
@app_commands.guild_only()
@app_commands.default_permissions(manage_guild=True)
async def status(interaction: discord.Interaction):
    if not await require_admin(interaction):
        return
    active = sum(1 for k in sessions if k[0] == interaction.channel_id)
    embed = discord.Embed(title="✦ Trạng thái AI Bot", color=GOLD_COLOR)
    embed.add_field(name="Model", value=f"`{DEFAULT_MODEL}`")
    embed.add_field(name="API Key", value=f"`#{current_key_idx + 1}/{len(GEMINI_API_KEYS)}`")
    embed.add_field(name="Phiên đang mở ở kênh", value=f"`{active}`")
    await interaction.response.send_message(embed=embed, ephemeral=True)


@bot.tree.command(name="ai", description="Hỏi đáp AI (có tìm web và đọc ảnh)")
@app_commands.describe(cauhoi="Câu hỏi của bạn", anh="Ảnh đính kèm (tùy chọn)")
async def ai(interaction: discord.Interaction, cauhoi: str, anh: discord.Attachment | None = None):
    warning = check_limit(interaction.user.id)
    if warning:
        await interaction.response.send_message(warning, ephemeral=True)
        return
    await interaction.response.defer()
    key = memory_key(interaction.channel_id, interaction.user.id)
    expire_if_idle(key)
    try:
        answer, sources = await answer_question(
            key, cauhoi, interaction.user.display_name, [anh] if anh else []
        )
        if len(answer) > 3500:
            answer = answer[:3500] + "\n... *(đã rút gọn)*"
        embed = discord.Embed(
            title="✦ Trợ lý AI", description=add_sources(answer, sources, 4096), color=GOLD_COLOR
        )
        embed.set_footer(text="Nội dung câu hỏi được gửi tới Google Gemini")
        await interaction.followup.send(embed=embed)
    except Exception as e:
        print(f"Lỗi /ai: {type(e).__name__}: {e}")
        await interaction.followup.send("AI đang bận, ní thử lại sau nha!")


def is_talking_to_someone_else(message: discord.Message) -> bool:
    if message.mention_everyone or message.role_mentions or message.mentions:
        return True
    if message.type == discord.MessageType.reply:
        replied = getattr(message.reference, "resolved", None)
        author = getattr(replied, "author", None)
        return author is None or author.id != bot.user.id
    return False


@bot.event
async def on_message(message: discord.Message):
    if message.author.bot:
        return
    if message.type not in (discord.MessageType.default, discord.MessageType.reply):
        return

    key = memory_key(message.channel.id, message.author.id)
    expire_if_idle(key)

    is_auto_channel = message.channel.id == AUTO_CHAT_CHANNEL_ID
    is_mentioned = bot.user in message.mentions
    in_session = key in sessions
    if not (is_auto_channel or is_mentioned or in_session):
        return
    if in_session and not is_mentioned and is_talking_to_someone_else(message):
        return

    prompt = message.content.replace(f"<@{bot.user.id}>", "").replace(f"<@!{bot.user.id}>", "").strip()

    if not is_auto_channel:
        if prompt.lower() in END_WORDS:
            forget(key)
            await message.reply("✦ Tạm biệt ní! Cần thì tag mình nha.", mention_author=False)
            return
        sessions.add(key)
        last_used[key] = time.time()

    has_images = any(a.content_type and a.content_type.startswith("image/") for a in message.attachments)
    if not prompt and not has_images:
        if is_mentioned:
            await message.reply("✦ Mình nghe đây, ní cứ nhắn tiếp (không cần tag).", mention_author=False)
        return

    now = time.time()
    warning = check_limit(message.author.id, now)
    if warning:
        if now - last_warned.get(message.author.id, 0) >= 60:  # chỉ nhắc 1 lần/phút
            last_warned[message.author.id] = now
            await message.reply(warning, mention_author=False)
        return

    async with message.channel.typing():
        try:
            answer, sources = await answer_question(
                key, prompt, message.author.display_name, message.attachments if has_images else []
            )
            if not is_auto_channel and key not in chat_histories:
                return  # người dùng đã bye trong lúc bot đang trả lời
            for i, part in enumerate(split_message(add_sources(answer, sources, 6000))):
                if i == 0:
                    await message.reply(part, mention_author=False, suppress_embeds=True)
                else:
                    await message.channel.send(part, suppress_embeds=True)
        except Exception as e:
            print(f"Lỗi chat: {type(e).__name__}: {e}")
            await message.reply("AI đang bận, ní thử lại sau nha!", mention_author=False)


if __name__ == "__main__":
    bot.run(BOT_TOKEN)
