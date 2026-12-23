// ==========================================
// Multi-Year Processing: 2002-2024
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
    folder: 'GEE_Exports_Algeria_NDVI',
    region: aoi.geometry(),
    scale: 1000,
    crs: 'EPSG:4326',
    maxPixels: 1e13
  });

  Export.image.toDrive({
    image: lst_with_QA,
    description: 'LST_' + year,
    folder: 'GEE_Exports_Algeria_LST',
    region: aoi.geometry(),
    scale: 1000,
    crs: 'EPSG:4326',
    maxPixels: 1e13
  });

  Export.image.toDrive({
    image: rain_final,
    description: 'Rainfall_' + year,
    folder: 'GEE_Exports_Algeria_Rainfall',
    region: aoi.geometry(),
    scale: 1000,
    crs: 'EPSG:4326',
    maxPixels: 1e13
  });
};

// ==========================================
// Loop Through All Years (2002-2024)
// ==========================================

for (var year = 2002; year <= 2024; year++) {
  processYear(year);
}

print('Export tasks created for years 2002-2024');
print('Total exports: 69 (23 years × 3 variables)');
print('Check the Tasks tab to run exports');

