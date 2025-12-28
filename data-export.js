// ==========================================
// Multi-Year Processing: 2000-2025
// ==========================================

// Define the Area of Interest (Algeria)
var aoi = ee.FeatureCollection('FAO/GAUL/2015/level0')
            .filter(ee.Filter.eq('ADM0_NAME', 'Algeria'));

Map.centerObject(aoi, 5);

// ==========================================
// Gap Filling Functions (The Hybrid Engine)
// ==========================================

// A. Temporal Interpolation (Linear Average of Neighbors)
var fillTemporalGaps = function(collection) {
  var colList = collection.toList(collection.size());
  
  var filledList = colList.map(function(img) {
    img = ee.Image(img);
    var currIndex = colList.indexOf(img);
    
    var prevIndex = currIndex.subtract(1).max(0);
    var nextIndex = currIndex.add(1).min(colList.size().subtract(1));
    
    var prevImg = ee.Image(colList.get(prevIndex));
    var nextImg = ee.Image(colList.get(nextIndex));
    
    var interpolated = prevImg.add(nextImg).divide(2);
    
    return img.unmask(interpolated)
              .copyProperties(img, ['system:time_start', 'system:index']);
  });
  
  return ee.ImageCollection(filledList);
};

// B. Spatial Smoothing (Gentle 3x3 Fill for Stubborn Gaps)
var fillSpatialGaps = function(collection) {
  return collection.map(function(img) {
    var smoothed = img.focal_mean({radius: 1.5, units: 'pixels', iterations: 1});
    return img.unmask(smoothed);
  });
};

// ==========================================
// Helper Functions
// ==========================================

var maskAndScaleLST = function(image) {
  var qc = image.select('QC_Day');
  var goodQuality = qc.bitwiseAnd(3).eq(0); 
  
  return image.select('LST_Day_1km')
              .multiply(0.02)
              .updateMask(goodQuality)
              .copyProperties(image, ['system:time_start']);
};

var maskAndScaleNDVI = function(image) {
  var qa = image.select('SummaryQA');
  var goodQuality = qa.bitwiseAnd(3).lte(1);
  
  return image.select('NDVI')
              .multiply(0.0001)
              .updateMask(goodQuality)
              .copyProperties(image, ['system:time_start']);
};

var createMonthlyCollection = function(collection, reducer, bandName, year) {
  var months = ee.List.sequence(1, 12);
  
  var monthlyImages = months.map(function(m) {
    var start = ee.Date.fromYMD(year, m, 1);
    var end = start.advance(1, 'month');
    
    var reduced = collection.filterDate(start, end)
                            .reduce(reducer)
                            .rename(bandName);
    
    var dateString = ee.Number(year).format('%d')
                        .cat('_')
                        .cat(ee.Number(m).format('%02d'));
    
    return reduced
           .set('system:time_start', start.millis())
           .set('system:index', dateString); 
  });
  
  return ee.ImageCollection.fromImages(monthlyImages);
};

var createMonthlyQACollection = function(collection, year, isLowQualityFn) {
  var months = ee.List.sequence(1, 12);
  var monthlyFlags = months.map(function(m) {
    var start = ee.Date.fromYMD(year, m, 1);
    var end = start.advance(1, 'month');

    var monthColl = collection.filterDate(start, end);
    var monthHasAny = ee.Algorithms.If(
      monthColl.size().gt(0),
      ee.Image(monthColl
        .map(function(img){ return isLowQualityFn(ee.Image(img)).rename('flag'); })
        .reduce(ee.Reducer.max())
      ).rename('flag').unmask(0),
      ee.Image.constant(0).rename('flag')
    );

    monthHasAny = ee.Image(monthHasAny)
                    .set('system:time_start', start.millis())
                    .set('system:index', ee.Number(year).format('%d').cat('_').cat(ee.Number(m).format('%02d')));
    return monthHasAny;
  });

  return ee.ImageCollection.fromImages(monthlyFlags);
};

var ndviIsLowQuality = function(img) {
  var qa = img.select('SummaryQA');
  return qa.bitwiseAnd(3).gt(1).rename('flag');
};

var lstIsLowQuality = function(img) {
  var qc = img.select('QC_Day');
  return qc.bitwiseAnd(3).neq(0).rename('flag');
};

// ==========================================
// Main Processing Function for Single Year
// ==========================================

var processYear = function(year) {
  var START_DATE = ee.Number(year).format('%d').cat('-01-01').getInfo();
  var END_DATE = ee.Number(year).format('%d').cat('-12-31').getInfo();
  
  // --- LST (MOD11A2) ---
  var LST_COLL = ee.ImageCollection('MODIS/061/MOD11A2')
                    .filterDate(START_DATE, END_DATE)
                    .filterBounds(aoi);
  var lst_processed = LST_COLL.map(maskAndScaleLST);

  // --- NDVI (MOD13Q1) ---
  var NDVI_COLL = ee.ImageCollection('MODIS/061/MOD13Q1')
                     .filterDate(START_DATE, END_DATE)
                     .filterBounds(aoi);
  var ndvi_processed = NDVI_COLL.map(maskAndScaleNDVI);

  // --- Rainfall (CHIRPS) ---
  var RAINFALL_COLL = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY')
                        .filterDate(START_DATE, END_DATE)
                        .filterBounds(aoi)
                        .select('precipitation');

  // --- Process NDVI ---
  var ndvi_monthly_raw = createMonthlyCollection(ndvi_processed, ee.Reducer.mean(), 'NDVI', year);
  var ndvi_filled_temporal = fillTemporalGaps(ndvi_monthly_raw);
  var ndvi_final = fillSpatialGaps(ndvi_filled_temporal).toBands();

  // --- Process LST ---
  var lst_monthly_raw = createMonthlyCollection(lst_processed, ee.Reducer.mean(), 'LST', year);
  var lst_filled_temporal = fillTemporalGaps(lst_monthly_raw);
  var lst_final = fillSpatialGaps(lst_filled_temporal).toBands();

  // --- Process Rain ---
  var rain_final = createMonthlyCollection(RAINFALL_COLL, ee.Reducer.sum(), 'Rain', year).toBands();

  // --- QA Flags ---
  var ndvi_monthly_flags = createMonthlyQACollection(NDVI_COLL, year, ndviIsLowQuality);
  var lst_monthly_flags  = createMonthlyQACollection(LST_COLL, year, lstIsLowQuality);

  var months = ee.List.sequence(1, 12);
  var combinedMonthlyFlagsList = months.map(function(m) {
    var idx = ee.Number(year).format('%d').cat('_').cat(ee.Number(m).format('%02d'));
    var nimg = ee.Image(ndvi_monthly_flags.filter(ee.Filter.eq('system:index', idx)).first()).select('flag').unmask(0);
    var limg = ee.Image(lst_monthly_flags.filter(ee.Filter.eq('system:index', idx)).first()).select('flag').unmask(0);
    return nimg.max(limg).rename('flag').set('system:index', idx);
  });
  var combinedMonthlyFlags = ee.ImageCollection.fromImages(combinedMonthlyFlagsList);

  var flagsBands = combinedMonthlyFlags.toBands();
  var QA_Total_Months = flagsBands.reduce(ee.Reducer.sum()).rename('QA_Total_Months').toInt();

  // Compute max_gap
  var monthsList = combinedMonthlyFlags.toList(12);
  var acc0 = ee.Image.constant([0, 0]).rename(['current', 'max']);
  var finalAccum = ee.Image(
    monthsList.iterate(function(monthImg, acc) {
      monthImg = ee.Image(monthImg);
      acc = ee.Image(acc);
      var flag = monthImg.select('flag').unmask(0);
      var current = flag.multiply(acc.select('current').add(1)).rename('current');
      var maxv = acc.select('max').max(current).rename('max');
      return current.addBands(maxv);
    }, acc0)
  );
  var max_gap = finalAccum.select('max').rename('max_gap').toInt();

  // Add QA bands
  var ndvi_with_QA = ndvi_final
      .addBands(QA_Total_Months.toDouble())
      .addBands(max_gap.toDouble());

  var lst_with_QA = lst_final
      .addBands(QA_Total_Months.toDouble())
      .addBands(max_gap.toDouble());

  // --- Export ---
  Export.image.toDrive({
    image: ndvi_with_QA,
    description: 'NDVI_' + year,
    folder: 'GEE_Exports_Algeria/NDVI',
    region: aoi.geometry(),
    scale: 1000,
    crs: 'EPSG:4326',
    maxPixels: 1e13
  });

  Export.image.toDrive({
    image: lst_with_QA,
    description: 'LST_' + year,
    folder: 'GEE_Exports_Algeria/LST',
    region: aoi.geometry(),
    scale: 1000,
    crs: 'EPSG:4326',
    maxPixels: 1e13
  });

  Export.image.toDrive({
    image: rain_final,
    description: 'Rainfall_' + year,
    folder: 'GEE_Exports_Algeria/Rainfall',
    region: aoi.geometry(),
    scale: 1000,
    crs: 'EPSG:4326',
    maxPixels: 1e13
  });
};

// ==========================================
// Loop Through All Years (2000-2025)
// ==========================================

for (var year = 2000; year <= 2025; year++) {
  processYear(year);
}

print('Export tasks created for years 2000-2025');
print('Total exports: 78 (26 years × 3 variables)');
print('Check the Tasks tab to run exports');

/*
// ==========================================
// 1. Define Area and Time
// ==========================================
var START_DATE = '2023-01-01';
var END_DATE = '2023-12-31';
var YEAR = 2023;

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

// ---------------------------
// ADDITION: Monthly QA flags + QA_Total_Months + max_gap
// ---------------------------

// Helper: make a monthly "any-low-quality" ImageCollection for a collection,
// given a function that converts an image to a 0/1 "low quality" image.
// Fixed: ensure each monthly image has a single band named 'flag'
var createMonthlyQACollection = function(collection, year, isLowQualityFn) {
  var months = ee.List.sequence(1, 12);
  var monthlyFlags = months.map(function(m) {
    var start = ee.Date.fromYMD(year, m, 1);
    var end = start.advance(1, 'month');

    var monthColl = collection.filterDate(start, end);
    var monthHasAny = ee.Algorithms.If(
      monthColl.size().gt(0),
      // map each img -> 0/1 low-quality band and reduce with max (rename result to 'flag')
      ee.Image(monthColl
        .map(function(img){ return isLowQualityFn(ee.Image(img)).rename('flag'); })
        .reduce(ee.Reducer.max())
      ).rename('flag').unmask(0),
      // else: return constant 0 image named 'flag'
      ee.Image.constant(0).rename('flag')
    );

    monthHasAny = ee.Image(monthHasAny)
                    .set('system:time_start', start.millis())
                    .set('system:index', ee.Number(year).format('%d').cat('_').cat(ee.Number(m).format('%02d')));
    return monthHasAny;
  });

  return ee.ImageCollection.fromImages(monthlyFlags);
};

// Define per-image low-quality detectors for NDVI and LST
var ndviIsLowQuality = function(img) {
  var qa = img.select('SummaryQA');
  // "low quality" if bitwiseAnd(3) > 1  (since you used <=1 as good)
  return qa.bitwiseAnd(3).gt(1).rename('flag');
};

var lstIsLowQuality = function(img) {
  var qc = img.select('QC_Day');
  // "low quality" if (bit0-1) != 0
  return qc.bitwiseAnd(3).neq(0).rename('flag');
};

// Build monthly flag collections from the RAW collections (before masking/filling)
var ndvi_monthly_flags = createMonthlyQACollection(NDVI_COLL, YEAR, ndviIsLowQuality); // 12 single-band images 'flag'
var lst_monthly_flags  = createMonthlyQACollection(LST_COLL,  YEAR, lstIsLowQuality);

// Combine per-month flags (logical OR of NDVI and LST flags). If you want only NDVI, skip this combine.
var months = ee.List.sequence(1, 12);
var combinedMonthlyFlagsList = months.map(function(m) {
  var idx = ee.Number(YEAR).format('%d').cat('_').cat(ee.Number(m).format('%02d'));
  var nimg = ee.Image(ndvi_monthly_flags.filter(ee.Filter.eq('system:index', idx)).first()).select('flag').unmask(0);
  var limg = ee.Image(lst_monthly_flags.filter(ee.Filter.eq('system:index', idx)).first()).select('flag').unmask(0);
  // logical OR
  return nimg.max(limg).rename('flag').set('system:index', idx);
});
var combinedMonthlyFlags = ee.ImageCollection.fromImages(combinedMonthlyFlagsList);

// QA_Total_Months = sum of monthly flags (0..12)
var flagsBands = combinedMonthlyFlags.toBands(); // band names like "2024_01_flag", ...
var QA_Total_Months = flagsBands.reduce(ee.Reducer.sum()).rename('QA_Total_Months').toInt();

// Compute max_gap: longest consecutive run of flagged months (per-pixel)
// We'll iterate over the 12-month list and keep two running bands: current_run, max_run
var monthsList = combinedMonthlyFlags.toList(12); // list of 12 single-band images

// initial accumulator: image with bands current=0, max=0
var acc0 = ee.Image.constant([0, 0]).rename(['current', 'max']);

// Iterate over the months in chronological order:
// For each month flag (0/1):
//   current = flag * (current + 1)
//   max = max(max, current)
var finalAccum = ee.Image(
  monthsList.iterate(function(monthImg, acc) {
    monthImg = ee.Image(monthImg);
    acc = ee.Image(acc);
    var flag = monthImg.select('flag').unmask(0);
    var current = flag.multiply(acc.select('current').add(1)).rename('current'); // increments if flag==1, else 0
    var maxv = acc.select('max').max(current).rename('max');
    return current.addBands(maxv);
  }, acc0)
);

var max_gap = finalAccum.select('max').rename('max_gap').toInt();

// (Optional) quick visual checks: QA_Total_Months and max_gap ranges
print('QA_Total_Months (sample)', QA_Total_Months);
print('max_gap (sample)', max_gap);

// ---------------------------
// Append QA bands to your NDVI (and/or other) final image
// Note: ndvi_final is currently an Image of monthly bands (toBands()).
// ---------------------------
var ndvi_with_QA = ndvi_final
    .addBands(QA_Total_Months.toDouble())
    .addBands(max_gap.toDouble());

var lst_with_QA = lst_final
    .addBands(QA_Total_Months.toDouble())
    .addBands(max_gap.toDouble());


// ==========================================
// 6. Export
// ==========================================

Export.image.toDrive({
  image: ndvi_with_QA,
  description: 'NDVI_HybridFilled_2023_with_QA_4',
  folder: 'GEE_Exports_Algeria',
  region: aoi.geometry(),
  scale: 1000,
  crs: 'EPSG:4326',
  maxPixels: 1e13
});

Export.image.toDrive({
  image: lst_with_QA,
  description: 'LST_HybridFilled_2023_with_QA',
  folder: 'GEE_Exports_Algeria',
  region: aoi.geometry(),
  scale: 1000,
  crs: 'EPSG:4326',
  maxPixels: 1e13
});

Export.image.toDrive({
  image: rain_final,
  description: 'Rainfall_Monthly_Stack_2023_with_QA',
  folder: 'GEE_Exports_Algeria',
  region: aoi.geometry(),
  scale: 1000,
  crs: 'EPSG:4326',
  maxPixels: 1e13
});

*/