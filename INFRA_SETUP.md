# Infrastructure Setup Guide — Personal AI OS

This guide walks you through setting up all the cloud infrastructure (Google Gemini, Supabase, and Discord) to run the ecosystem, obtain all secrets for your `.env` file, and prepare the database.

---

## 📋 The Agent Roster (Codenames)
For your Discord interface, logs, and system telemetry, our agents are named after anime masterminds:

1. **Planner Agent** → **Shikamaru** (*Naruto*): Strategic roadmap scheduling. Runs in `#planner`.
2. **Research Agent** → **Senku** (*Dr. Stone*): Paper search, GitHub crawling. Runs in `#papers` & `#github`.
3. **Learning Agent** → **Korosensei** (*Assassination Classroom*): Explanations, lessons, quizzes. Runs in `#learning` & `#revision`.
4. **Coding Agent** → **Edward** (*Fullmetal Alchemist*): Code generation, refactoring (equivalent exchange). Runs in `#coding` & `#review`.
5. **News Agent** → **Morgans** (*One Piece*): "BIG NEWS!" Daily automated updates. Runs in `#ai-news`.
6. **Memory Agent** → **Robin** (*One Piece*): Deciphering and querying historical embeddings.

---

## 🛠️ Step-by-Step Setup

### Phase 1: Google Gemini API Key
1. Go to **[Google AI Studio](https://aistudio.google.com/)**.
2. Log in with your Google account.
3. Click the **Get API Key** button in the sidebar.
4. Click **Create API Key**.
5. Select or create a Google Cloud Project (or select "Create API key in new project").
6. Copy the generated key (starts with `AIzaSy...`).
7. Open `.env` in your project root and fill in:
   ```env
   GEMINI_API_KEY=your_copied_key_here
   ```

---

### Phase 2: Supabase (Database & Vector Store)
1. Go to **[Supabase](https://supabase.com/)** and sign up/log in.
2. Click **New Project** and choose/create an organization.
3. Set your project details:
   * **Name:** `personal-ai-os`
   * **Database Password:** *Choose a strong password and write it down.*
   * **Region:** Select a region close to your physical location (e.g., `South Asia (Mumbai)` or `Southeast Asia (Singapore)`).
   * **Plan:** Free Tier.
4. Click **Create new project** and wait for the database provision to complete (1–2 minutes).
5. At the top of your project page, click the **Connect** button:
   * Select **Python** or **Direct Connection**.
   * Under **Direct Connection**, copy the **URI** connection string.
   * Replace `[YOUR-PASSWORD]` in that URI with the database password you chose in Step 3.
   * Paste it into your `.env` file:
     ```env
     DATABASE_URL=postgresql://postgres.ngjijifspcqhtgltxheq:[YOUR-PASSWORD]@aws-0-ap-south-1.pooler.supabase.com:6543/postgres
     ```
6. In your Supabase Dashboard sidebar, click the gear icon (**Project Settings**) → **API Keys** (or look inside the Connect modal):
   * Copy the new **Publishable Key** (formerly `anon`) and paste as:
     ```env
     SUPABASE_URL=https://your-project-id.supabase.co
     SUPABASE_ANON_KEY=eyJhbGciOi...
     ```
   * Copy the **Secret Key** (formerly `service_role` — click reveal) and paste as:
     ```env
     SUPABASE_SERVICE_KEY=eyJhbGciOi...
     ```
7. **Create Tables & Schema**:
   * In the Supabase sidebar, click on **SQL Editor** (terminal icon).
   * Click **New query**.
   * Copy the contents of the database migration file: [001_initial.sql](file:///c:/Users/Office/Documents/Personal%20AI%20Ecosystem/db/migrations/001_initial.sql).
   * Paste it into the query editor.
   * Click **Run** (bottom right).
   * **Supabase Security Warning**: If a popup warns you that the query creates tables without Row Level Security, click **Run and enable RLS** (recommended). Our Python backend connects directly as the database administrator and will bypass this security wall, keeping your data safe from the public web.

---

### Phase 3: Discord Bot Setup
1. Go to the **[Discord Developer Portal](https://discord.com/developers/applications)**.
2. Click **New Application** (top right) and name it `Personal AI OS`.
3. In the left menu, select **Bot**.
4. Scroll down to **Privileged Gateway Intents** and enable:
   * **Server Members Intent**
   * **Message Content Intent**
5. Scroll up to the **Token** section and click **Reset Token**.
6. Copy the token and paste it into your `.env` file:
   ```env
   DISCORD_TOKEN=your_bot_token_here
   ```
7. Create a new Discord server in your Discord App (click the `+` sign on the server list) and name it **AI HQ**.
8. Enable **Developer Mode** in Discord:
   * Go to **User Settings** (gear icon near your name) → **Advanced** (under App Settings) → Toggle **Developer Mode** to **ON**.
9. Right-click your server's name in the left panel and click **Copy Server ID**.
10. Paste it into `.env`:
    ```env
    DISCORD_GUILD_ID=your_server_id_here
    ```
11. **Invite the bot**:
    * In the Developer Portal, go to **OAuth2** → **URL Generator**.
    * Check `bot` and `applications.commands` (for slash commands).
    * Under **Bot Permissions**, check:
      * `Send Messages`
      * `Embed Links`
      * `Read Message History`
      * `Use Slash Commands`
    * Scroll down and copy the generated URL.
    * Open the URL in a new browser tab, select your **AI HQ** server, and authorize it.

---

### Phase 4: Create Discord Channels
Create the following channel categories and text channels exactly as shown (all lowercase):

* **📚 LEARNING**
  * `#planner`
  * `#learning`
  * `#revision`
* **🔬 RESEARCH**
  * `#papers`
  * `#github`
  * `#benchmarks`
* **💻 CODING**
  * `#coding`
  * `#review`
  * `#architecture`
* **📁 PROJECTS**
  * `#project-ai-os`
  * `#experiments`
* **📰 NEWS**
  * `#ai-news`
* **🧠 PERSONAL**
  * `#journal`
  * `#ideas`
* **⚙️ ADMIN**
  * `#logs`
  * `#status`

---

## 🧪 Verifying Your Setup
Once `.env` is fully populated, run:
```powershell
uv run pytest tests/ -v
```
If the tests pass, you are ready to write code!
