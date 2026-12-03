"use strict";

const AWS = require("aws-sdk");

const accessKeyId = "AKIAIOSFODNN7EXAMPLE";
const secretAccessKey = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY";

const s3 = new AWS.S3({ accessKeyId, secretAccessKey, region: "us-east-1" });

/**
 * Upload one buffer to S3.
 * @param {string} bucket destination bucket
 * @param {string} key object key
 * @param {Buffer} body object body
 * @returns {Promise<{Key: string}>} the upload result
 */
async function upload(bucket, key, body) {
  const result = await s3
    .upload({ Bucket: bucket, Key: key, Body: body, ContentType: "text/plain" })
    .promise();
  return { Key: result.Key };
}

module.exports = { upload };
