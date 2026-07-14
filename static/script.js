let historyChart = null;
let forecastChart = null;

// ==========================================
// Predict
// ==========================================

async function predict() {

    let symbol = document
        .getElementById("symbol")
        .value
        .trim();

    if (symbol === "") {

        symbol = "AAPL";

    }

    symbol = symbol.toUpperCase();

    try {

        const response = await fetch(

            `/predict?symbol=${symbol}`

        );

        const data = await response.json();

        if (data.error) {

            alert(data.error);

            return;

        }

        updateCards(data);

        loadHistory(symbol);

        loadForecast(symbol);

        loadComparison();

        loadAnalysis(symbol);

    }

    catch (err) {

        console.log(err);

        alert("Server Error");

    }

}

// ==========================================
// Dashboard Cards
// ==========================================

function updateCards(data) {

    document.getElementById(

        "currentPrice"

    ).innerHTML =

        "$" + data.current_price;

    document.getElementById(

        "predictedPrice"

    ).innerHTML =

        "$" + data.summary.last_prediction;

    document.getElementById(

        "trend"

    ).innerHTML =

        data.summary.trend;

    document.getElementById(

        "confidence"

    ).innerHTML =

        data.summary.confidence + "%";

    document.getElementById(

        "recommendation"

    ).innerHTML =

        data.recommendation.recommendation;

    const reasons = document.getElementById(

        "reasons"

    );

    reasons.innerHTML = "";

    data.recommendation.reasons.forEach(r => {

        let li = document.createElement("li");

        li.innerHTML = r;

        reasons.appendChild(li);

    });

}

// ==========================================
// Historical Chart
// ==========================================

async function loadHistory(symbol) {

    const response = await fetch(

        `/history?symbol=${symbol}`

    );

    const data = await response.json();

    const labels = [];

    const prices = [];

    data.forEach(item => {

        labels.push(item.date);

        prices.push(item.price);

    });

    if(historyChart){

        historyChart.destroy();

    }

    historyChart = new Chart(

        document
            .getElementById("historyChart"),

        {

            type:"line",

            data:{

                labels:labels,

                datasets:[{

                    label:"Historical",

                    data:prices,

                    tension:0.3

                }]

            },

            options:{

                responsive:true

            }

        }

    );

}

// ==========================================
// Forecast
// ==========================================

async function loadForecast(symbol){

    const response = await fetch(

        `/forecast?symbol=${symbol}`

    );

    const data = await response.json();

    const labels=[];

    const values=[];

    data.forecast.forEach((price,index)=>{

        labels.push(

            "Day "+(index+1)

        );

        values.push(price);

    });

    if(forecastChart){

        forecastChart.destroy();

    }

    forecastChart = new Chart(

        document
        .getElementById("forecastChart"),

        {

            type:"bar",

            data:{

                labels:labels,

                datasets:[{

                    label:"Forecast",

                    data:values

                }]

            },

            options:{

                responsive:true

            }

        }

    );

}

// ==========================================
// Analysis
// ==========================================

// ==========================================
// Analysis
// ==========================================

async function loadAnalysis(symbol){

    const response = await fetch(
        `/analysis?symbol=${symbol}`
    );

    const data = await response.json();

    console.log(data);

    document.getElementById("rsi").innerHTML =
        data.RSI.toFixed(2);

    document.getElementById("macd").innerHTML =
        data.MACD.toFixed(2);

    document.getElementById("ema20").innerHTML =
        data.EMA20.toFixed(2);

    document.getElementById("ema50").innerHTML =
        data.EMA50.toFixed(2);

}
// ==========================================
// Comparison
// ==========================================

async function loadComparison(){

    const response = await fetch(

        "/comparison"

    );

    const data = await response.json();

    const table = document.getElementById(

        "comparisonTable"

    );

    table.innerHTML="";

    Object.keys(data).forEach(model=>{

        let row=`

        <tr>

        <td>${model}</td>

        <td>${data[model].MAE}</td>

        <td>${data[model].RMSE}</td>

        <td>${data[model].MAPE}</td>

        <td>${data[model].R2}</td>

        </tr>

        `;

        table.innerHTML+=row;

    });

}

// ==========================================
// Theme
// ==========================================

function toggleTheme(){

    document.body.classList.toggle(

        "dark"

    );

}

// ==========================================
// Start
// ==========================================

window.onload=function(){

    predict();

}

