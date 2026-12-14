from breeze_connect import BreezeConnect

from broker_secrets import load_breeze_secrets

SECRETS = load_breeze_secrets()
API_KEY = SECRETS["API_KEY"]
API_SECRET = SECRETS["API_SECRET"]
SESSION_TOKEN = SECRETS["SESSION_TOKEN"]

breeze = BreezeConnect(api_key=API_KEY)
breeze.generate_session(api_secret=API_SECRET,
                        session_token=SESSION_TOKEN)

print("Breeze session established; account endpoints were not queried.")