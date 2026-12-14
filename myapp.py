import urllib.parse
from breeze_connect import BreezeConnect

from broker_secrets import load_breeze_secrets

SECRETS = load_breeze_secrets()
API_KEY = SECRETS["API_KEY"]
API_SECRET = SECRETS["API_SECRET"]
SESSION_TOKEN = SECRETS["SESSION_TOKEN"]
print("https://api.icicidirect.com/apiuser/login?api_key=" + urllib.parse.quote_plus(API_KEY))

breeze = BreezeConnect(api_key=API_KEY)
breeze.generate_session(api_secret=API_SECRET,
                        session_token=SESSION_TOKEN)


print(breeze.get_customer_details(api_session=SESSION_TOKEN))
print(breeze.get_funds())
print(breeze.get_demat_holdings())
print(breeze.get_portfolio_holdings(
    exchange_code="NSE",
    from_date="2026-01-01T06:00:00.000Z",
    to_date="2026-12-14T06:00:00.000Z",
    stock_code="",
    portfolio_type=""))