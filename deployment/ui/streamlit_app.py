import requests
import streamlit as st

API = "https://real-estate-service-599002306349.europe-west1.run.app"

DISTRICTS = [
    "Lisboa", "Porto", "Setúbal", "Braga", "Faro", "Coimbra", "Aveiro",
    "Leiria", "Santarém", "Castelo Branco", "Viana do Castelo", "Évora",
    "Portalegre", "Vila Real", "Guarda", "Beja", "Bragança", "Viseu",
    "Ilha de Santa Maria", "Ilha de São Miguel", "Ilha Terceira",
    "Ilha de Porto Santo", "Ilha da Madeira", "Ilha do Faial",
    "Ilha das Flores", "Ilha do Pico",
]
TYPES = [
    "Apartment", "House", "Duplex", "Other - Residential",
    "Studio", "Mansion", "Manor", "Estate",
]
# Adjust these to the exact values your model was trained on
ENERGY = ["A+", "A", "B", "B-", "C", "D", "E", "F"]


def tri_state(label):
    choice = st.selectbox(label, ["Unknown", "Yes", "No"])
    return {"Unknown": None, "Yes": True, "No": False}[choice]


st.set_page_config(page_title="Portugal Real Estate Price Predictor")
st.title("Portugal Real Estate Price Predictor")

col1, col2 = st.columns(2)
with col1:
    district = st.selectbox("District *", DISTRICTS)
    city = st.text_input("City *", "Cascais")
    type_ = st.selectbox("Type *", TYPES)
    energy = st.selectbox("Energy certificate *", ENERGY)
    floor = st.text_input("Floor (optional)")
    conservation = st.text_input("Conservation status (optional)")
with col2:
    town = st.text_input("Town *", "Cascais e Estoril")
    garage = tri_state("Garage")
    elevator = tri_state("Elevator")
    bedrooms = st.number_input("Bedrooms", min_value=0, value=None, step=1)
    bathrooms = st.number_input("Bathrooms", min_value=0, value=None, step=1)
    parking = st.number_input("Parking spots", min_value=0, value=None, step=1)

st.subheader("Areas and dates")
col3, col4 = st.columns(2)
with col3:
    total_area = st.number_input("Total area (m²)", min_value=0.0, value=None)
    living_area = st.number_input("Living area (m²)", min_value=0.0, value=None)
    lot_size = st.number_input("Lot size (m²)", min_value=0.0, value=None)
with col4:
    built_area = st.number_input("Built area (m²)", min_value=0.0, value=None)
    construction_year = st.number_input(
        "Construction year", min_value=1800, max_value=2026, value=None, step=1
    )

if st.button("Predict", type="primary"):
    payload = {
        "District": district,
        "City": city,
        "Town": town,
        "Type": type_,
        "EnergyCertificate": energy,
        "Floor": floor or None,
        "ConservationStatus": conservation or None,
        "Garage": garage,
        "Elevator": elevator,
        "NumberOfBedrooms": bedrooms,
        "NumberOfBathrooms": bathrooms,
        "Parking": parking,
        "TotalArea": total_area,
        "LivingArea": living_area,
        "LotSize": lot_size,
        "BuiltArea": built_area,
        "ConstructionYear": construction_year,
    }
    with st.spinner("Calling the model..."):
        try:
            r = requests.post(f"{API}/predict", json=payload, timeout=30)
            if r.ok:
                price = r.json()["predicted_price_eur"]
                st.metric("Predicted price", f"{price:,.0f} €")
            else:
                st.error(r.json().get("detail", r.text))
        except requests.RequestException as e:
            st.error(f"Could not reach the API: {e}")