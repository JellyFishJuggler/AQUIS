export const LEAFLET_HTML = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
<title>AQUIS Map</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<link rel="stylesheet" href="https://unpkg.com/leaflet.markercluster@1.5.3/dist/MarkerCluster.css" />
<link rel="stylesheet" href="https://unpkg.com/leaflet.markercluster@1.5.3/dist/MarkerCluster.Default.css" />
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  html, body, #map { width: 100%; height: 100%; background: #EEF4FF; }
  .leaflet-control-attribution { font-size: 9px !important; opacity: 0.75; }
  .leaflet-bottom.leaflet-right { bottom: 96px !important; right: 10px !important; }
  .station-marker {
    width: 16px; height: 16px; border-radius: 50%;
    background: #FFFFFF;
    display: flex; align-items: center; justify-content: center;
    transition: transform 0.15s ease;
  }
  .station-marker .dot {
    width: 9px; height: 9px; border-radius: 50%;
  }
  .station-marker.inactive {
    width: 14px; height: 14px;
    background: rgba(241, 245, 249, 0.85);
    border: 2px dashed #64748B;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.15);
    opacity: 0.78;
  }
  .station-marker.inactive .dot {
    width: 4px; height: 4px;
    background: #64748B;
  }
  .area-search-pin {
    width: 22px; height: 22px; border-radius: 50%;
    background: rgba(2, 132, 199, 0.22);
    border: 2.5px solid #0284C7;
    display: flex; align-items: center; justify-content: center;
    box-shadow: 0 0 0 6px rgba(2, 132, 199, 0.14);
  }
  .area-search-pin .inner {
    width: 8px; height: 8px; border-radius: 50%; background: #0284C7;
  }
  .marker-cluster-small, .marker-cluster-medium, .marker-cluster-large {
    background-color: rgba(2, 132, 199, 0.20) !important;
  }
  .marker-cluster-small div, .marker-cluster-medium div, .marker-cluster-large div {
    background-color: rgba(2, 132, 199, 0.88) !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
    font-family: -apple-system, sans-serif !important;
  }
  .error-overlay {
    position: fixed; top: 0; left: 0; right: 0; bottom: 0;
    background: #E8F0FE; display: flex; flex-direction: column;
    align-items: center; justify-content: center; z-index: 9999;
    font-family: -apple-system, sans-serif;
  }
  .error-overlay.hidden { display: none; }
  .error-overlay p { color: #64748B; font-size: 14px; margin-top: 12px; }
  .error-overlay .icon { font-size: 48px; }
</style>
</head>
<body>
<div id="map"></div>
<div id="error-overlay" class="error-overlay">
  <div class="icon">🗺️</div>
  <p>Map tiles failed to load — check connection</p>
</div>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script src="https://unpkg.com/leaflet.markercluster@1.5.3/dist/leaflet.markercluster.js"></script>
<script>
(function() {
  var UP_CENTER = [26.8467, 80.9462];
  var UP_ZOOM = 6.5;
  var map, mcg, geojsonLayer = null, areaMarker = null, tilesLoaded = false;

  function postMsg(obj) {
    try { window.ReactNativeWebView.postMessage(JSON.stringify(obj)); } catch(e) {}
  }

  function makeIcon(color, isInactive) {
    if (isInactive) {
      return L.divIcon({
        className: '',
        html: '<div class="station-marker inactive"><div class="dot"></div></div>',
        iconSize: [14, 14],
        iconAnchor: [7, 7]
      });
    }
    return L.divIcon({
      className: '',
      html: '<div class="station-marker" style="border: 2px solid ' + color + '; box-shadow: 0 0 0 3px ' + color + '33, 0 2px 4px rgba(15,23,42,0.18);"><div class="dot" style="background:' + color + ';"></div></div>',
      iconSize: [16, 16],
      iconAnchor: [8, 8]
    });
  }

  function init() {
    map = L.map('map', { center: UP_CENTER, zoom: UP_ZOOM, zoomControl: false, attributionControl: true });
    L.control.zoom({ position: 'bottomright' }).addTo(map);

    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OSM</a>',
      maxZoom: 19
    }).on('load', function() {
      tilesLoaded = true;
      document.getElementById('error-overlay').classList.add('hidden');
      postMsg({ type: 'mapReady' });
    }).on('error', function() {
      if (!tilesLoaded) document.getElementById('error-overlay').classList.remove('hidden');
    }).addTo(map);

    mcg = L.markerClusterGroup({ maxClusterRadius: 42, spiderfyOnMaxZoom: true, showCoverageOnHover: false, disableClusteringAtZoom: 14 });
    map.addLayer(mcg);

    setTimeout(function() {
      if (!tilesLoaded) {
        document.getElementById('error-overlay').classList.remove('hidden');
        postMsg({ type: 'mapReady' });
      }
    }, 8000);
  }

  window.setStations = function(stationsJson) {
    if (!map || !mcg) return;
    var stations = typeof stationsJson === 'string' ? JSON.parse(stationsJson) : stationsJson;
    if (!Array.isArray(stations)) return;
    mcg.clearLayers();
    var added = 0;
    for (var i = 0; i < stations.length; i++) {
      var s = stations[i];
      var lat = s.lat || s.latitude;
      var lon = s.lon || s.longitude;
      if (!lat || !lon || (lat === 0 && lon === 0)) continue;
      var slug = s.slug || '';
      var color = s.color || '#64748B';
      var isInactive = !!s.isInactive;
      var m = L.marker([lat, lon], { icon: makeIcon(color, isInactive) });
      (function(sl, st, di) {
        m.on('click', function() { postMsg({ type: 'markerClick', slug: sl, station: st, district: di }); });
      })(slug, s.station || '', s.district || '');
      mcg.addLayer(m);
      added++;
    }
    postMsg({ type: 'stationsRendered', count: added });
  };

  window.setGeojson = function(gj) {
    if (!map) return;
    var geojson = typeof gj === 'string' ? JSON.parse(gj) : gj;
    if (!geojson) return;
    if (geojsonLayer) { map.removeLayer(geojsonLayer); geojsonLayer = null; }
    geojsonLayer = L.geoJSON(geojson, {
      style: {
        color: 'rgba(2, 132, 199, 0.35)',
        weight: 1.2,
        fillColor: 'rgba(2, 132, 199, 0.03)',
        fillOpacity: 0.03
      }
    }).addTo(map);
  };

  window.resetView = function() {
    if (!map) return;
    if (areaMarker) { map.removeLayer(areaMarker); areaMarker = null; }
    map.setView(UP_CENTER, UP_ZOOM, { animate: true });
  };

  window.focusStation = function(lat, lon, zoom) {
    if (!map || !lat || !lon) return;
    map.setView([lat, lon], zoom || 14, { animate: true });
  };

  window.fitBoundsCoords = function(coords) {
    if (!map || !Array.isArray(coords) || coords.length === 0) return;
    if (coords.length === 1) {
      map.setView(coords[0], 13, { animate: true });
      return;
    }
    var bounds = L.latLngBounds(coords);
    if (bounds.isValid()) {
      map.fitBounds(bounds, {
        paddingTopLeft: [28, 175],
        paddingBottomRight: [28, 150],
        maxZoom: 12,
        animate: true
      });
    }
  };

  window.setAreaPin = function(lat, lon, coordsToFit) {
    if (!map || !lat || !lon) return;
    if (areaMarker) { map.removeLayer(areaMarker); areaMarker = null; }
    areaMarker = L.marker([lat, lon], {
      interactive: false,
      icon: L.divIcon({
        className: '',
        html: '<div class="area-search-pin"><div class="inner"></div></div>',
        iconSize: [22, 22],
        iconAnchor: [11, 11]
      })
    }).addTo(map);
    if (Array.isArray(coordsToFit) && coordsToFit.length > 0) {
      var all = coordsToFit.concat([[lat, lon]]);
      window.fitBoundsCoords(all);
    } else {
      map.setView([lat, lon], 11, { animate: true });
    }
  };

  window.clearAreaPin = function() {
    if (map && areaMarker) { map.removeLayer(areaMarker); areaMarker = null; }
  };

  init();
})();
</script>
</body>
</html>`;
