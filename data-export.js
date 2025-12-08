// ==========================================
// 1. Define Area and Time
// ==========================================
var START_DATE = '2024-01-01';
var END_DATE = '2024-12-31';
var YEAR = 2024;

// Define the Area of Interest (Algeria)
var aoi = ee.FeatureCollection('FAO/GAUL/2015/level0')
            .filter(ee.Filter.eq('ADM0_NAME', 'Algeria'));

Map.centerObject(aoi, 5);

// ==========================================
// 2. Data Collections & Masking
// ==========================================

// --- LST (MOD11A2) ---
var LST_COLL = ee.ImageCollection('MODIS/061/MOD11A2')
                  .filterDate(START_DATE, END_DATE)
                  .filterBounds(aoi);

var maskAndScaleLST = function(image) {
  var qc = image.select('QC_Day');
  // Bit 0-1: Mandatory QA flags (00 = produced, good quality)
  var goodQuality = qc.bitwiseAnd(3).eq(0); 
  
  return image.select('LST_Day_1km')
              .multiply(0.02) // Scale to Kelvin
              .updateMask(goodQuality)
              .copyProperties(image, ['system:time_start']);
};
var lst_processed = LST_COLL.map(maskAndScaleLST);

// --- NDVI (MOD13Q1) ---
var NDVI_COLL = ee.ImageCollection('MODIS/061/MOD13Q1')
                   .filterDate(START_DATE, END_DATE)
                   .filterBounds(aoi);

var maskAndScaleNDVI = function(image) {
  var qa = image.select('SummaryQA');
  // 0: Good data, 1: Marginal data
  var goodQuality = qa.bitwiseAnd(3).lte(1);
  
  return image.select('NDVI')
              .multiply(0.0001) // Scale factor
              .updateMask(goodQuality)
              .copyProperties(image, ['system:time_start']);
};
var ndvi_processed = NDVI_COLL.map(maskAndScaleNDVI);

// --- Rainfall (CHIRPS) - No Gap Fill needed usually, but logic applies
var RAINFALL_COLL = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY')
                      .filterDate(START_DATE, END_DATE)
                      .filterBounds(aoi)
                      .select('precipitation');

// ==========================================
// 3. Gap Filling Functions (The Hybrid Engine)
// ==========================================

// A. Temporal Interpolation (Linear Average of Neighbors)
var fillTemporalGaps = function(collection) {
  // Convert to List to access indices
  var colList = collection.toList(collection.size());
  
  // Iterate over the list
  var filledList = colList.map(function(img) {
    img = ee.Image(img);
    var currIndex = colList.indexOf(img);
    
    // Define Previous and Next images (Handling edges by clamping)
    var prevIndex = currIndex.subtract(1).max(0);
    var nextIndex = currIndex.add(1).min(colList.size().subtract(1));
    
    var prevImg = ee.Image(colList.get(prevIndex));
    var nextImg = ee.Image(colList.get(nextIndex));
    
    // Calculate simple linear interpolation (Mean of t-1 and t+1)
    // We unmask the neighbors with the current image to handle edge cases slightly better
    var interpolated = prevImg.add(nextImg).divide(2);
    
    // Fill the current image ONLY where it is masked
    return img.unmask(interpolated)
              .copyProperties(img, ['system:time_start', 'system:index']);
  });
  
  return ee.ImageCollection(filledList);
};

// B. Spatial Smoothing (Gentle 3x3 Fill for Stubborn Gaps)
var fillSpatialGaps = function(collection) {
  return collection.map(function(img) {
    // 3x3 square kernel, radius 1.5 pixels covers 3x3
    var smoothed = img.focal_mean({radius: 1.5, units: 'pixels', iterations: 1});
    
    // Only fill PIXELS that are STILL masked after temporal step
    return img.unmask(smoothed);
  });
};


// ==========================================
// 4. Monthly Aggregation & Pipeline
// ==========================================

// Helper to create monthly collection (Modified to return Collection, not Bands)
var createMonthlyCollection = function(collection, reducer, bandName) {
  var months = ee.List.sequence(1, 12);
  
  var monthlyImages = months.map(function(m) {
    var start = ee.Date.fromYMD(YEAR, m, 1);
    var end = start.advance(1, 'month');
    
    var reduced = collection.filterDate(start, end)
                            .reduce(reducer)
                            .rename(bandName);
    
    var dateString = ee.Number(YEAR).format('%d')
                        .cat('_')
                        .cat(ee.Number(m).format('%02d'));
    
    return reduced
           .set('system:time_start', start.millis())
           .set('system:index', dateString); 
  });
  
  return ee.ImageCollection.fromImages(monthlyImages);
};

// --- Process NDVI ---
var ndvi_monthly_raw = createMonthlyCollection(ndvi_processed, ee.Reducer.mean(), 'NDVI');
// Apply Hybrid Fill: Temporal first, then Spatial
var ndvi_filled_temporal = fillTemporalGaps(ndvi_monthly_raw);
var ndvi_final = fillSpatialGaps(ndvi_filled_temporal).toBands(); // Convert to bands at the very end

// --- Process LST ---
var lst_monthly_raw = createMonthlyCollection(lst_processed, ee.Reducer.mean(), 'LST');
// Apply Hybrid Fill
var lst_filled_temporal = fillTemporalGaps(lst_monthly_raw);
var lst_final = fillSpatialGaps(lst_filled_temporal).toBands();

// --- Process Rain (Usually doesn't need gap fill, just stacking) ---
var rain_final = createMonthlyCollection(RAINFALL_COLL, ee.Reducer.sum(), 'Rain').toBands();


// ==========================================
// 5. Verification
// ==========================================

// Visual Check: Compare Raw vs Filled for January (Index 0)
// Note: Band names change after toBands (e.g., "2024_01_NDVI")
var bandNameJan = ee.String(ee.Number(YEAR).format('%d')).cat('_01_NDVI');

// Get raw January image for comparison (we have to pull it from the raw collection)
var raw_jan = ee.Image(ndvi_monthly_raw.first());

Map.addLayer(raw_jan, 
  {min: 0, max: 0.8, palette: ['red', 'yellow', 'green']}, 
  'NDVI Raw (Jan)'
);

Map.addLayer(ndvi_final.select(0), 
  {min: 0, max: 0.8, palette: ['red', 'yellow', 'green']}, 
  'NDVI Hybrid Filled (Jan)'
);

// ==========================================
// 6. Export
// ==========================================

Export.image.toDrive({
  image: ndvi_final,
  description: 'NDVI_HybridFilled_2024',
  folder: 'GEE_Exports_Algeria',
  region: aoi.geometry(),
  scale: 1000,
  crs: 'EPSG:4326',
  maxPixels: 1e13
});

Export.image.toDrive({
  image: lst_final,
  description: 'LST_HybridFilled_2024',
  folder: 'GEE_Exports_Algeria',
  region: aoi.geometry(),
  scale: 1000,
  crs: 'EPSG:4326',
  maxPixels: 1e13
});

Export.image.toDrive({
  image: rain_final,
  description: 'Rainfall_Monthly_Stack_2024',
  folder: 'GEE_Exports_Algeria',
  region: aoi.geometry(),
  scale: 5000,
  crs: 'EPSG:4326',
  maxPixels: 1e13
});






/*
// 1. Define Area and Time
var START_DATE = '2024-01-01';
var END_DATE = '2024-12-31';
var YEAR = 2024;

// Define the Area of Interest (Algeria)
var aoi = ee.FeatureCollection('FAO/GAUL/2015/level0')
            .filter(ee.Filter.eq('ADM0_NAME', 'Algeria'));

Map.centerObject(aoi, 5);

// ==========================================
// 2. Data Collections & Masking
// ==========================================

// --- LST (MOD11A2) ---
var LST_COLL = ee.ImageCollection('MODIS/061/MOD11A2')
                  .filterDate(START_DATE, END_DATE)
                  .filterBounds(aoi);

var maskAndScaleLST = function(image) {
  var qc = image.select('QC_Day');
  // Bit 0-1: Mandatory QA flags (00 = produced, good quality)
  var goodQuality = qc.bitwiseAnd(3).eq(0); 
  
  return image.select('LST_Day_1km')
              .multiply(0.02) // Scale to Kelvin
              .updateMask(goodQuality)
              .copyProperties(image, ['system:time_start']);
};
var lst_processed = LST_COLL.map(maskAndScaleLST);


// --- NDVI (MOD13Q1) ---
var NDVI_COLL = ee.ImageCollection('MODIS/061/MOD13Q1')
                   .filterDate(START_DATE, END_DATE)
                   .filterBounds(aoi);

var maskAndScaleNDVI = function(image) {
  var qa = image.select('SummaryQA');
  // 0: Good data, 1: Marginal data
  var goodQuality = qa.bitwiseAnd(3).lte(1);
  
  return image.select('NDVI')
              .multiply(0.0001) // Scale factor
              .updateMask(goodQuality)
              .copyProperties(image, ['system:time_start']);
};
var ndvi_processed = NDVI_COLL.map(maskAndScaleNDVI);


// --- Rainfall (CHIRPS) ---
var RAINFALL_COLL = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY')
                      .filterDate(START_DATE, END_DATE)
                      .filterBounds(aoi)
                      .select('precipitation');

// ==========================================
// 3. Monthly Aggregation & Stacking
// ==========================================

// Helper function to create a monthly stack
var createMonthlyStack = function(collection, reducer, bandNamePrefix) {
  var months = ee.List.sequence(1, 12);
  
  var monthlyImages = months.map(function(m) {
    var start = ee.Date.fromYMD(YEAR, m, 1);
    var end = start.advance(1, 'month');
    
    // Filter collection for this month
    var filtered = collection.filterDate(start, end);
    
    // Reduce (Mean for LST/NDVI, Sum for Rain)
    var reduced = filtered.reduce(reducer).rename(bandNamePrefix);
    
    // ----------------------------------------------------------------
    // 💥 CORRECTED LINE 78 (Now Line 79):
    // Convert the JavaScript variable YEAR to ee.Number first, then to ee.String
    // ----------------------------------------------------------------
    var dateString = ee.Number(YEAR).format('%d') // Convert 2024 (JS) to '2024' (EE String)
                       .cat('_')
                       .cat(ee.Number(m).format('%02d')); // '01', '02', etc.
    
    return reduced
           .set('system:time_start', start.millis())
           .set('system:index', dateString); 
  });
  
  // Convert list of images to a single ImageCollection, then to a multi-band Image
  return ee.ImageCollection.fromImages(monthlyImages).toBands();
};
// Create the Stacks
// Note: toBands() will name bands as "imageID_bandName", e.g., "2024_01_NDVI"
var ndvi_stack = createMonthlyStack(ndvi_processed, ee.Reducer.mean(), 'NDVI');
var lst_stack = createMonthlyStack(lst_processed, ee.Reducer.mean(), 'LST');
var rain_stack = createMonthlyStack(RAINFALL_COLL, ee.Reducer.sum(), 'Rain');

// Verify on Map (Displaying just the first month/band as a check)
Map.addLayer(ndvi_stack.select(0), {min: 0, max: 0.8, palette: ['red', 'yellow', 'green']}, 'NDVI Jan');

// ==========================================
// 4. Export "Optimized" Files (GeoTIFF)
// ==========================================

// Export NDVI Stack
Export.image.toDrive({
  image: ndvi_stack,
  description: 'NDVI_Monthly_Stack_2024',
  folder: 'GEE_Exports_Algeria',
  region: aoi.geometry(),
  scale: 1000, // 1km resolution (Match MODIS LST)
  crs: 'EPSG:4326',
  maxPixels: 1e13
});

// Export LST Stack
Export.image.toDrive({
  image: lst_stack,
  description: 'LST_Monthly_Stack_2024',
  folder: 'GEE_Exports_Algeria',
  region: aoi.geometry(),
  scale: 1000, // 1km resolution
  crs: 'EPSG:4326',
  maxPixels: 1e13
});

// Export Rainfall Stack
Export.image.toDrive({
  image: rain_stack,
  description: 'Rainfall_Monthly_Stack_2024',
  folder: 'GEE_Exports_Algeria',
  region: aoi.geometry(),
  scale: 5000, // ~5km resolution (CHIRPS native is ~5.5km)
  crs: 'EPSG:4326',
  maxPixels: 1e13
});

*/

