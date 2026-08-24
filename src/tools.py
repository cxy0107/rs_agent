import numpy as np

def calculate_ndvi(nir_band, red_band):
    """计算归一化植被指数 NDVI。输入为 numpy 数组。"""
    ndvi = (nir_band - red_band) / (nir_band + red_band + 1e-8)
    return {
        "ndvi_mean": float(np.nanmean(ndvi)),
        "ndvi_max": float(np.nanmax(ndvi)),
        "ndvi_min": float(np.nanmin(ndvi)),
        "interpretation": interpret_ndvi(float(np.nanmean(ndvi)))
    }

def interpret_ndvi(ndvi_value):
    if ndvi_value < 0: return "可能为水体或云覆盖"
    elif ndvi_value < 0.2: return "裸土或建筑区域，植被稀少"
    elif ndvi_value < 0.5: return "中等植被覆盖"
    else: return "高植被覆盖，植被健康"

def calculate_ndwi(green_band, nir_band):
    """计算归一化差异水体指数 NDWI"""
    ndwi = (green_band - nir_band) / (green_band + nir_band + 1e-8)
    return {
        "ndwi_mean": float(np.nanmean(ndwi)),
        "water_pixel_ratio": float(np.sum(ndwi > 0) / ndwi.size),
    }

def extract_water_body(ndwi, threshold=0.0):
    """基于 NDWI 阈值提取水体"""
    water_mask = ndwi > threshold
    return {
        "water_pixels": int(np.sum(water_mask)),
        "total_pixels": int(ndwi.size),
        "water_ratio": float(np.sum(water_mask) / ndwi.size),
    }

def band_statistics(band):
    """计算单波段统计信息"""
    return {
        "mean": float(np.nanmean(band)),
        "std": float(np.nanstd(band)),
        "min": float(np.nanmin(band)),
        "max": float(np.nanmax(band)),
        "median": float(np.nanmedian(band)),
    }

def generate_sample_data(size=(512, 512)):
    """生成模拟遥感数据用于测试（不需要真实影像）"""
    np.random.seed(42)
    nir = np.random.normal(0.3, 0.1, size)
    red = np.random.normal(0.2, 0.1, size)
    green = np.random.normal(0.25, 0.1, size)
    nir[300:, :200] = 0.1  # 左下角模拟水体
    red[300:, :200] = 0.05
    green[300:, :200] = 0.15
    return {"nir": nir, "red": red, "green": green}
