const NUMBER_FIELDS = [
  "longitude", "latitude", "housing_median_age", "total_rooms",
  "total_bedrooms", "population", "households", "median_income",
];

document.getElementById("predictForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const result = document.getElementById("result");
  const body = { ocean_proximity: document.getElementById("ocean_proximity").value };
  for (const id of NUMBER_FIELDS) body[id] = Number(document.getElementById(id).value);

  result.innerText = "Predicting…";
  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await response.json();
    result.innerText = response.ok
      ? `Predicted median house value: $${data.predicted_median_house_value.toLocaleString()}`
      : `Error: ${data.error}`;
  } catch (err) {
    result.innerText = "Could not reach the API. Is app.py running?";
  }
});
