// UI labels in Portuguese — built for Infraestruturas de Portugal (IP)
import React, { useState } from 'react';
import axios from 'axios';
import './FileUpload.css';

const API_URL = process.env.REACT_APP_API_URL || '';

const FileUpload = () => {
  const [files, setFiles] = useState([]);
  const [directoryFiles, setDirectoryFiles] = useState([]);
  const [model, setModel] = useState('Bibloco.pt');
  const [uploadProgress, setUploadProgress] = useState(0);
  const [errorMessage, setErrorMessage] = useState('');
  const [successMessage, setSuccessMessage] = useState('');

  const handleFileChange = (event) => {
    setFiles([...event.target.files]);
  };

  const handleDirectoryChange = (event) => {
    setDirectoryFiles([...event.target.files]);
  };

  const handleModelChange = (event) => {
    setModel(event.target.value);
  };

  const uploadFiles = async () => {
    const totalFiles = [...files, ...directoryFiles];
    const chunkSize = 20;
    const totalChunks = Math.ceil(totalFiles.length / chunkSize);

    let zipPaths = [];
    let allFiles = [];

    setUploadProgress(0);
    setErrorMessage('');
    setSuccessMessage('');

    for (let chunkIndex = 0; chunkIndex < totalChunks; chunkIndex++) {
      const chunk = totalFiles.slice(chunkIndex * chunkSize, (chunkIndex + 1) * chunkSize);
      const formData = new FormData();

      chunk.forEach(file => {
        formData.append('files', file);
      });
      formData.append('model', model);

      try {
        console.log(`Uploading chunk ${chunkIndex + 1} of ${totalChunks}`);
        const response = await axios.post(`${API_URL}/api/upload`, formData, {
          onUploadProgress: (progressEvent) => {
            const progress = ((chunkIndex + 1) / totalChunks) * 100;
            setUploadProgress(progress);
          },
        });

        console.log('Response:', response.data);
        zipPaths.push(response.data.zip_path);
        allFiles = allFiles.concat(response.data.all_files);
      } catch (error) {
        console.error('Upload failed', error);
        setErrorMessage('Upload failed. Please try again.');
        return;
      }
    }

    try {
      console.log('Combining zips');
      const combineResponse = await axios.post(`${API_URL}/api/combine_zips`, { zip_paths: zipPaths, all_files: allFiles }, {
        responseType: 'blob',
      });

      const url = window.URL.createObjectURL(combineResponse.data);

      const a = document.createElement('a');
      a.href = url;
      a.download = 'combined_output_files.zip';
      document.body.appendChild(a);
      a.click();
      window.URL.revokeObjectURL(url);
      document.body.removeChild(a);

      setSuccessMessage('Upload completed! Downloading the ZIP file.');
    } catch (error) {
      console.error('Combining zips failed', error);
      setErrorMessage('Combining zips failed. Please try again.');
    }
  };

  return (
    <div className="file-upload-container">
      <h1>Aplicação para deteção de ativos</h1>
      <form>
        <div className="file-input-container">
          <label htmlFor="files">Escolha um conjunto de imagens:</label>
          <input type="file" id="files" name="files" multiple onChange={handleFileChange} />
          <button type="button" onClick={() => document.getElementById('files').click()}>Escolher Imagens</button>
          <span id="file-chosen">{files.length} file(s) chosen</span>
        </div>

        <div className="file-input-container">
          <label htmlFor="directory">Escolha uma diretoria:</label>
          <input type="file" id="directory" name="directory" webkitdirectory="true" multiple onChange={handleDirectoryChange} />
          <button type="button" onClick={() => document.getElementById('directory').click()}>Escolher Diretoria</button>
          <span id="directory-chosen">{directoryFiles.length} file(s) chosen from directory</span>
        </div>

        <label htmlFor="model">Escolha um modelo:</label>
        <select name="model" id="model" value={model} onChange={handleModelChange}>
          <option value="Bibloco.pt">Detecção - Travessa Bibloco</option>
          <option value="Baliza.pt">Detecção - Baliza de Convel</option>
          <option value="Travessa_madeira.pt">Detecção - Travessa de Madeira</option>
          <option value="Travessa_betao.pt">Detecção - Travessa de Betão</option>
          <option value="AMV.pt">Detecção - AMV</option>
          <option value="lr.pt">Detecção - Lr</option>
        </select>

        <button type="button" onClick={uploadFiles}>Upload</button>
      </form>

      <div className="progress">
        <div className="progress-bar" style={{ width: `${uploadProgress}%` }}>
          {uploadProgress > 0 && `${Math.round(uploadProgress)}%`}
        </div>
      </div>

      {errorMessage && <div className="error-message">{errorMessage}</div>}
      {successMessage && <div className="success-message">{successMessage}</div>}
    </div>
  );
};

export default FileUpload;