import React, { useCallback } from 'react';
import { useDropzone } from 'react-dropzone';
import './FileUploader.css';

function FileUploader({ onFilesSelected, disabled }) {
  const onDrop = useCallback(acceptedFiles => {
    if (onFilesSelected && acceptedFiles.length > 0) {
      onFilesSelected(acceptedFiles);
    }
  }, [onFilesSelected]);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'image/*': ['.png', '.jpg', '.jpeg'],
      'video/*': ['.mp4', '.avi', '.mov']
    },
    multiple: false,
    disabled
  });

  return (
    <div
      {...getRootProps()}
      className={`file-uploader ${isDragActive ? 'drag-active' : ''} ${disabled ? 'disabled' : ''}`}
    >
      <input {...getInputProps()} />
      <div className="upload-icon">📁</div>
      {isDragActive ? (
        <p>Отпустите файл здесь...</p>
      ) : (
        <>
          <p>Перетащите файл сюда или нажмите для выбора</p>
          <p className="upload-hint">Поддерживаются: JPG, PNG, MP4, AVI, MOV</p>
        </>
      )}
    </div>
  );
}

export default FileUploader;
