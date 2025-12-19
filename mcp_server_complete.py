from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import ollama
import requests
from datetime import datetime
import os
from dotenv import load_dotenv


# ==================== CONFIGURATION ====================

load_dotenv()

app = FastAPI(title="EMSI MCP - Météo & News")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OLLAMA_HOST = 'http://localhost:11434'
OPENWEATHER_API_KEY = os.getenv('OPENWEATHER_API_KEY', '')
NEWS_API_KEY = os.getenv('NEWS_API_KEY', '')

client = ollama.Client(host=OLLAMA_HOST)


# ==================== REQUEST MODELS ====================

class WeatherRequest(BaseModel):
    city: str
    model: str = "llama3:latest"


class NewsRequest(BaseModel):
    topic: str = "technology"
    country: str = "us"
    limit: int = 5
    model: str = "llama3:latest"


# ==================== WEATHER TOOL ====================

@app.post("/weather")
async def weather_tool(request: WeatherRequest):
    try:
        if not OPENWEATHER_API_KEY:
            return {
                "success": False,
                "error": "⚠️ Clé API OpenWeatherMap manquante. Veuillez ajouter OPENWEATHER_API_KEY dans votre fichier .env"
            }

        url = (
            f"https://api.openweathermap.org/data/2.5/weather?q={request.city}"
            f"&appid={OPENWEATHER_API_KEY}&units=metric&lang=fr"
        )

        print(f"🌍 APPEL API OpenWeatherMap pour la ville: {request.city}")
        
        response = requests.get(url, timeout=10)
        
        print(f"✅ Réponse API reçue - Status: {response.status_code}")

        if response.status_code == 401:
            return {
                "success": False,
                "error": "❌ Clé API OpenWeatherMap invalide. Vérifiez votre fichier .env"
            }
        
        if response.status_code == 404:
            return {
                "success": False,
                "error": f"❌ Ville non trouvée: {request.city}"
            }
        
        if response.status_code != 200:
            return {
                "success": False,
                "error": f"❌ Erreur API météo (code {response.status_code})"
            }

        data = response.json()

        weather_data = {
            "city": data["name"],
            "country": data["sys"]["country"],
            "temperature": round(data["main"]["temp"], 1),
            "feels_like": round(data["main"]["feels_like"], 1),
            "humidity": data["main"]["humidity"],
            "description": data["weather"][0]["description"],
            "wind_speed": data["wind"]["speed"],
            "pressure": data["main"]["pressure"],
        }

        prompt = f"""Voici le bulletin météo pour {weather_data['city']}, {weather_data['country']}:
- Température: {weather_data['temperature']}°C (ressenti: {weather_data['feels_like']}°C)
- Conditions: {weather_data['description']}
- Humidité: {weather_data['humidity']}%
- Vent: {weather_data['wind_speed']} m/s
- Pression: {weather_data['pressure']} hPa

Écris un résumé météo naturel et convivial en 2-3 phrases."""

        try:
            llm_response = client.chat(
                model=request.model,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0.7}
            )
            
            ai_summary = llm_response["message"]["content"]
        except Exception as llm_error:
            ai_summary = f"🌤️ Météo à {weather_data['city']}: {weather_data['temperature']}°C, {weather_data['description']}. Ressenti: {weather_data['feels_like']}°C. Humidité: {weather_data['humidity']}%."

        return {
            "success": True,
            "response": ai_summary,
            "raw": weather_data,
        }

    except requests.exceptions.Timeout:
        return {
            "success": False,
            "error": "⏱️ Délai d'attente dépassé pour l'API météo"
        }
    except requests.exceptions.ConnectionError:
        return {
            "success": False,
            "error": "🌐 Erreur de connexion à l'API météo. Vérifiez votre connexion internet."
        }
    except KeyError as e:
        return {
            "success": False,
            "error": f"❌ Données météo incomplètes: champ manquant {str(e)}"
        }
    except Exception as e:
        return {
            "success": False,
            "error": f"❌ Erreur inattendue: {str(e)}"
        }


# ==================== NEWS TOOL ====================

@app.post("/news")
async def news_tool(request: NewsRequest):
    try:
        NEWS_API_ORG_KEY = os.getenv('NEWS_API_KEY', '')
        
        if NEWS_API_ORG_KEY:
            print(f"📰 APPEL NewsAPI.org pour le sujet: {request.topic}")
            
            url = "https://newsapi.org/v2/top-headlines"
            params = {
                "apiKey": NEWS_API_ORG_KEY,
                "category": request.topic,
                "country": request.country,
                "pageSize": request.limit
            }
            
            response = requests.get(url, params=params, timeout=10)
            print(f"✅ Réponse NewsAPI.org - Status: {response.status_code}")
            
            if response.status_code == 200:
                data = response.json()
                articles = data.get("articles", [])[:request.limit]
                
                if articles:
                    formatted = ""
                    for i, article in enumerate(articles, 1):
                        formatted += f"""
ARTICLE {i}:
Titre : {article.get('title')}
Description : {article.get('description')}
Source : {article.get('source', {}).get('name')}
URL : {article.get('url')}
"""

                    prompt = f"""Voici les dernières actualités sur {request.topic}:

{formatted}

Fais un résumé clair et engageant en français.
"""

                    try:
                        llm_response = client.chat(
                            model=request.model,
                            messages=[{"role": "user", "content": prompt}],
                        )
                        ai_summary = llm_response["message"]["content"]
                    except:
                        ai_summary = f"📰 Dernières actualités sur {request.topic}:\n\n" + "\n".join([f"• {a.get('title')}" for a in articles[:3]])

                    return {
                        "success": True,
                        "response": ai_summary,
                        "articles": [
                            {
                                "title": a.get("title"),
                                "url": a.get("url"),
                                "source": a.get("source", {}).get("name"),
                                "published": a.get("publishedAt"),
                            }
                            for a in articles
                        ],
                    }
        
        return {
            "success": False,
            "error": """⚠️ API News non configurée.

Pour activer les actualités, obtenez une clé gratuite:

1. Allez sur https://newsapi.org/
2. Créez un compte gratuit (100 requêtes/jour)
3. Copiez votre clé API
4. Ajoutez dans votre fichier .env:
   NEWS_API_KEY=votre_cle_ici
5. Redémarrez le serveur

Catégories disponibles: business, entertainment, general, health, science, sports, technology"""
        }

    except requests.exceptions.Timeout:
        return {"success": False, "error": "⏱️ Délai d'attente dépassé pour l'API News"}
    except requests.exceptions.ConnectionError:
        return {"success": False, "error": "🌐 Erreur de connexion à l'API News"}
    except Exception as e:
        return {"success": False, "error": f"❌ Erreur: {str(e)}"}


# ==================== HEALTH CHECK ====================

@app.get("/health")
async def health_check():
    status = {
        "ollama": False,
        "weather_api": bool(OPENWEATHER_API_KEY),
        "news_api": bool(NEWS_API_KEY),
    }

    try:
        client.list()
        status["ollama"] = True
    except:
        pass

    return {
        "status": "healthy" if status["ollama"] else "degraded",
        "services": status,
        "timestamp": datetime.now().isoformat(),
    }


# ==================== INTERFACE WEB ====================

@app.get("/", response_class=HTMLResponse)
async def home():
    return HTMLResponse("""
    <!DOCTYPE html>
    <html lang="fr">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>EMSI MCP - Météo & News</title>
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }
            body { 
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                padding: 40px 20px;
                min-height: 100vh;
            }
            .container { 
                background: white; 
                padding: 40px; 
                border-radius: 20px; 
                max-width: 800px; 
                margin: auto;
                box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            }
            h1 { 
                color: #667eea; 
                margin-bottom: 10px;
                font-size: 2.5em;
                text-align: center;
            }
            .subtitle {
                text-align: center;
                color: #666;
                margin-bottom: 40px;
                font-size: 1.1em;
            }
            .section {
                background: #f8f9ff;
                padding: 25px;
                border-radius: 15px;
                margin-bottom: 25px;
                border: 2px solid #e0e7ff;
            }
            h2 { 
                color: #667eea; 
                margin-bottom: 15px;
                font-size: 1.5em;
            }
            input { 
                width: 100%; 
                padding: 15px; 
                border-radius: 10px; 
                border: 2px solid #e0e7ff; 
                font-size: 1em;
                transition: border 0.3s;
            }
            input:focus {
                outline: none;
                border-color: #667eea;
            }
            button { 
                padding: 15px; 
                margin-top: 15px; 
                width: 100%; 
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white; 
                border: none; 
                border-radius: 10px; 
                cursor: pointer;
                font-size: 1.1em;
                font-weight: bold;
                transition: transform 0.2s, box-shadow 0.2s;
            }
            button:hover { 
                transform: translateY(-2px);
                box-shadow: 0 10px 20px rgba(102, 126, 234, 0.4);
            }
            button:active {
                transform: translateY(0);
            }
            .result { 
                background: #ffffff;
                padding: 20px; 
                margin-top: 30px; 
                white-space: pre-wrap; 
                border-radius: 15px; 
                min-height: 80px;
                border: 2px solid #e0e7ff;
                line-height: 1.6;
            }
            .error { 
                background: #fee; 
                color: #c33;
                border-color: #fcc;
            }
            .success { 
                background: #e8f5e9; 
                color: #2e7d32;
                border-color: #a5d6a7;
            }
            .loading { 
                color: #667eea; 
                font-style: italic;
                text-align: center;
            }
            .emoji {
                font-size: 1.2em;
                margin-right: 5px;
            }
        </style>
    </head>
    <body>
        <div class="container">

            <h1>🚀 EMSI MCP</h1>
            <p class="subtitle">Météo & Actualités avec IA</p>

            <div class="section">
                <h2><span class="emoji">🌤️</span>Météo</h2>
                <input id="weatherCity" placeholder="Entrez une ville (ex: Casablanca, Paris, Tokyo...)" value="Casablanca" />
                <button onclick="weather()">Obtenir la Météo</button>
            </div>

            <div class="section">
                <h2><span class="emoji">📰</span>Actualités</h2>
                <input id="newsTopic" placeholder="Catégorie (technology, sports, business, health...)" value="technology" />
                <button onclick="news()">Obtenir les News</button>
            </div>

            <div class="result" id="result">
                <div style="text-align: center; color: #999;">
                    Les résultats s'afficheront ici...
                </div>
            </div>
        </div>

        <script>
            const API = "http://localhost:8000";

            function show(text, type = '') {
                const resultDiv = document.getElementById("result");
                resultDiv.innerText = text;
                resultDiv.className = 'result ' + type;
            }

            async function weather() {
                let city = document.getElementById("weatherCity").value;
                if (!city.trim()) {
                    show("⚠️ Veuillez entrer une ville", "error");
                    return;
                }
                
                show("⏳ Récupération de la météo...", "loading");
                
                try {
                    let res = await fetch(API + "/weather", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ city })
                    });
                    let data = await res.json();
                    show(data.response || data.error, data.success ? "success" : "error");
                } catch (e) {
                    show("❌ Erreur de connexion: " + e.message, "error");
                }
            }

            async function news() {
                let topic = document.getElementById("newsTopic").value;
                if (!topic.trim()) {
                    show("⚠️ Veuillez entrer un sujet", "error");
                    return;
                }
                
                show("⏳ Récupération des actualités...", "loading");
                
                try {
                    let res = await fetch(API + "/news", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ topic })
                    });
                    let data = await res.json();
                    show(data.response || data.error, data.success ? "success" : "error");
                } catch (e) {
                    show("❌ Erreur de connexion: " + e.message, "error");
                }
            }
        </script>
    </body>
    </html>
    """)


# ==================== RUN SERVER ====================

if __name__ == "__main__":
    import uvicorn
    print("🚀 EMSI MCP Server - Météo & News")
    print("📍 Interface: http://localhost:8000")
    print("📊 Health Check: http://localhost:8000/health")
    uvicorn.run(app, host="0.0.0.0", port=8000)