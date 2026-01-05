// get-binance-data.js
const ccxt = require("ccxt");

console.log(ccxt.exchanges);

// Créer une instance de l'échange Binance
const binance = new ccxt.binance();

async function fetchData() {
  try {
    // Récupérer les informations du marché pour BTC/USDT
    const markets = await binance.fetchMarkets();

    // Trouver le marché BTC/USDT parmi les données récupérées
    const btcMarket = markets.find((market) => market.symbol === "BTC/USDT");

    if (btcMarket) {
      // Afficher les informations du marché BTC/USDT
      console.log("Informations du marché BTC/USDT :");
      console.log("Nom du marché:", btcMarket.symbol);
      console.log("Base currency:", btcMarket.base);
      console.log("Quote currency:", btcMarket.quote);
      console.log("Type du marché:", btcMarket.type);
      console.log("Précision de la quantité:", btcMarket.precision.amount);
      console.log("Précision du prix:", btcMarket.precision.price);
    } else {
      console.log("Le marché BTC/USDT n'a pas été trouvé.");
    }
  } catch (error) {
    console.error(
      "Erreur lors de la récupération des données de Binance:",
      error
    );
  }
}

// Appeler la fonction pour récupérer et afficher les données
fetchData();
