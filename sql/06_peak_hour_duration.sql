-- Q06. Peak vs off-peak trip duration, normalised by distance, split by day type.
SELECT
  day_type,
  IF(is_peak_hour = 1, 'peak', 'off_peak')            AS period,
  COUNT(*)                                            AS trips,
  ROUND(AVG(trip_duration), 1)                        AS avg_duration_s,
  APPROX_QUANTILES(trip_duration, 100)[OFFSET(50)]    AS p50_duration_s,
  APPROX_QUANTILES(trip_duration, 100)[OFFSET(90)]    AS p90_duration_s,
  ROUND(AVG(distance_km), 2)                          AS avg_distance_km,
  ROUND(SUM(trip_duration) / SUM(distance_km), 1)     AS seconds_per_km,
  ROUND(AVG(speed_kmph), 2)                           AS avg_speed_kmph
FROM `${TRIPS}`
WHERE pickup_date BETWEEN DATE '${START_DATE}' AND DATE '${END_DATE}'
GROUP BY day_type, period
ORDER BY day_type, period
