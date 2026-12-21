-- Q09. Monthly volume, vendor share and passenger mix.
SELECT
  DATE_TRUNC(pickup_date, MONTH)                             AS month,
  COUNT(*)                                                   AS trips,
  ROUND(100 * COUNTIF(vendor_id = 2) / COUNT(*), 2)          AS vendor2_pct,
  ROUND(AVG(passenger_count), 3)                             AS avg_passengers,
  ROUND(100 * COUNTIF(passenger_count = 1) / COUNT(*), 2)    AS solo_trip_pct,
  ROUND(AVG(distance_km), 3)                                 AS avg_distance_km
FROM `${TRIPS}`
WHERE pickup_date BETWEEN DATE '${START_DATE}' AND DATE '${END_DATE}'
GROUP BY month
ORDER BY month
