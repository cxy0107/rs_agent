from src.tools import calculate_ndvi, generate_sample_data

data = generate_sample_data()
ndvi_result = calculate_ndvi(data["nir"], data["red"])
print("NDVI 结果:", ndvi_result)