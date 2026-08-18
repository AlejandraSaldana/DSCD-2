const API_URL = "http://127.0.0.1:8000/predict";

const form = document.getElementById("predictForm");
const resultado = document.getElementById("resultado");

form.addEventListener("submit", async (e) => {
    e.preventDefault();

    const datos = {
        age: Number(document.getElementById("age").value),
        job: document.getElementById("job").value,
        marital: document.getElementById("marital").value,
        education: document.getElementById("education").value,
        balance: Number(document.getElementById("balance").value),
        housing: document.getElementById("housing").value,
        loan: document.getElementById("loan").value,
        campaign: Number(document.getElementById("campaign").value)
    };

    resultado.style.display = "block";

    try {
        const response = await fetch(API_URL, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(datos)
        });

        const data = await response.json();

        if (!response.ok) {
            resultado.className = "error";
            resultado.innerHTML = "Los datos ingresados no son válidos.";
            return;
        }

        const porcentaje = (data.probability * 100).toFixed(1);

        if (data.prediction === "yes") {
            resultado.className = "interesado";
        } else {
            resultado.className = "no-interesado";
        }

        resultado.innerHTML = `
            <p><strong>Probabilidad:</strong> ${porcentaje}%</p>
            <p><strong>Resultado:</strong> ${data.classification}</p>
        `;

    } catch (error) {
        resultado.className = "error";
        resultado.innerHTML = "No se pudo conectar con la API.";
    }
});

