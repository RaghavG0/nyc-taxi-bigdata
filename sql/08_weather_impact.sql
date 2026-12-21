-- Q7a. Rain vs dry days: demand and travel speed (weather joined in Spark).
WITH daily AS (
  SELECT pickup_date, ANY_VALUE(is_rain) AS is_rain, ANY_VALUE(precipitation) AS precipitation,
         COUNT(*) AS trips, AVG(speed_kmph) AS avg_speed, AVG(trip_duration) AS avg_duration
  FROM `${TRIPS}`
  WHERE pickup_date BETWEEN DATE '${START_DATE}' AND DATE '${END_DATE}'
  GROUP BY pickup_date
)
SELECT
  IF(is_rain = 1, 'rain', 'dry')        AS day_weather,
  COUNT(*)                              AS days,
  ROUND(AVG(trips), 1)                  AS avg_trips_per_day,
  ROUND(AVG(avg_speed), 2)              AS avg_speed_kmph,
  ROUND(AVG(avg_duration), 1)           AS avg_duration_s,
  ROUND(AVG(precipitation), 3)          AS avg_precip_in
FROM daily
GROUP BY day_weather
ORDER BY day_weather
