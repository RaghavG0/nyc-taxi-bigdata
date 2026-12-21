-- Q02. Hour-of-day demand: total trips, trips per day, share of all trips.
SELECT
  pickup_hour,
  COUNT(*)                                                  AS trips,
  ROUND(COUNT(*) / COUNT(DISTINCT pickup_date), 1)          AS avg_trips_per_day,
  ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (), 2)          AS pct_of_trips,
  ROUND(AVG(trip_duration), 1)                              AS avg_duration_s,
  MAX(is_peak_hour)                                         AS is_peak_hour
FROM `${TRIPS}`
WHERE pickup_date BETWEEN DATE '${START_DATE}' AND DATE '${END_DATE}'
GROUP BY pickup_hour
ORDER BY pickup_hour
